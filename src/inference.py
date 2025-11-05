
import os
import glob
import time
import random
import json
import random
import argparse
import datetime
from PIL import Image

import cv2
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

from network_gc import UNet_multi as msunet_gc
from network_sinus import UNet_multi as msunet_sinus
#from utils import *
from stitching import stitch, Canvas
from utilities import TissueDetect, ln_post_processing


class PNGSlideAdapter:
    """
    Adapter class to make PNG images work with openslide-like interface.
    Assumes PNG is at 10x magnification.
    """
    def __init__(self, image_path):
        self.image = Image.open(image_path).convert('RGB')
        self.width, self.height = self.image.size
        # Assume 10x magnification
        self.base_magnification = 10
        # For PNG at 10x, we only have one level (no downsampling)
        self.level_downsamples = [1]
        self.level_dimensions = [(self.width, self.height)]
        self.properties = {
            openslide.PROPERTY_NAME_OBJECTIVE_POWER: '10',
            openslide.PROPERTY_NAME_MPP_X: '1.0',  # Placeholder values
            openslide.PROPERTY_NAME_MPP_Y: '1.0'
        }
        self._image_array = np.array(self.image)
        
    @property
    def dimensions(self):
        return (self.width, self.height)
    
    def read_region(self, location, level, size):
        """
        Read a region from the PNG image.
        location: (y, x) tuple to match openslide convention (row, col)
        size: (width, height) tuple
        """
        y, x = location  # Note: openslide uses (y, x) order
        w, h = size
        
        # Ensure we don't go out of bounds
        x = max(0, min(x, self.width - 1))
        y = max(0, min(y, self.height - 1))
        w = min(w, self.width - x)
        h = min(h, self.height - y)
        
        # Extract region from numpy array and convert to PIL Image
        # NumPy arrays use [row, col] indexing, so [y:y+h, x:x+w]
        region = self._image_array[y:y+h, x:x+w]
        return Image.fromarray(region)
    
    def get_thumbnail(self, size):
        """
        Get a thumbnail of the image.
        size: (width, height) tuple
        """
        return self.image.resize(size, Image.LANCZOS)


class OMETIFFSlideAdapter:
    """
    Adapter class to make OME-TIFF images work with openslide-like interface.
    Uses tifffile library to read OME-TIFF files.
    """
    def __init__(self, image_path):
        try:
            import tifffile
        except ImportError:
            raise ImportError("tifffile library is required for OME-TIFF support. Install with: pip install tifffile")
        
        self.image_path = image_path
        with tifffile.TiffFile(image_path) as tif:
            # Get OME metadata
            ome_metadata = tif.ome_metadata
            if ome_metadata is not None:
                # Try to extract magnification from OME metadata
                # This is a simplified approach - OME metadata parsing can be more complex
                self.base_magnification = 10  # Default assumption
                self.mpp_x = 1.0
                self.mpp_y = 1.0
            else:
                self.base_magnification = 10
                self.mpp_x = 1.0
                self.mpp_y = 1.0
            
            # Get image dimensions from first series/level
            series = tif.series[0] if tif.series else None
            if series:
                # OME-TIFF can have multiple levels (pyramids)
                self.level_dimensions = []
                self.level_downsamples = []
                for level in series.levels:
                    shape = level.shape
                    # OME-TIFF typically has shape (T, C, Z, Y, X) or similar
                    # For 2D images, we need to find Y and X dimensions
                    if len(shape) >= 2:
                        # Assume last two dimensions are Y and X
                        height, width = shape[-2], shape[-1]
                        self.level_dimensions.append((width, height))
                        if len(self.level_downsamples) == 0:
                            self.level_downsamples.append(1)
                        else:
                            # Calculate downsample factor
                            base_width = self.level_dimensions[0][0]
                            downsample = base_width / width
                            self.level_downsamples.append(int(downsample))
            else:
                # Fallback: read first page
                page = tif.pages[0]
                self.width = page.imagewidth
                self.height = page.imagelength
                self.level_dimensions = [(self.width, self.height)]
                self.level_downsamples = [1]
        
        # Store properties for compatibility
        self.properties = {
            openslide.PROPERTY_NAME_OBJECTIVE_POWER: str(self.base_magnification),
            openslide.PROPERTY_NAME_MPP_X: str(self.mpp_x),
            openslide.PROPERTY_NAME_MPP_Y: str(self.mpp_y)
        }
        
        # Store full image array for level 0
        self._image_array = None
        
    @property
    def dimensions(self):
        return self.level_dimensions[0]
    
    def read_region(self, location, level, size):
        """
        Read a region from the OME-TIFF image.
        location: (y, x) tuple to match openslide convention (row, col)
        size: (width, height) tuple
        """
        import tifffile
        y, x = location
        w, h = size
        
        level_idx = min(level, len(self.level_dimensions) - 1)
        level_width, level_height = self.level_dimensions[level_idx]
        
        # Ensure we don't go out of bounds
        x = max(0, min(x, level_width - 1))
        y = max(0, min(y, level_height - 1))
        w = min(w, level_width - x)
        h = min(h, level_height - y)
        
        # Read the region from the OME-TIFF
        with tifffile.TiffFile(self.image_path) as tif:
            series = tif.series[0] if tif.series else None
            if series and level_idx < len(series.levels):
                level_data = series.levels[level_idx]
                # Read the region
                # For OME-TIFF, we need to handle the dimension order
                # Assuming shape is (T, C, Z, Y, X) or (C, Y, X) or (Y, X)
                image_data = level_data.asarray()
                
                # Handle different dimension orders
                if len(image_data.shape) == 2:
                    # (Y, X)
                    region = image_data[y:y+h, x:x+w]
                elif len(image_data.shape) == 3:
                    # Could be (C, Y, X) or (Y, X, C)
                    if image_data.shape[0] < 10:  # Likely (C, Y, X)
                        # Take first 3 channels if RGB, or grayscale to RGB
                        if image_data.shape[0] >= 3:
                            region = np.transpose(image_data[:3, y:y+h, x:x+w], (1, 2, 0))
                        else:
                            # Grayscale to RGB
                            region = np.stack([image_data[0, y:y+h, x:x+w]] * 3, axis=-1)
                    else:  # Likely (Y, X, C)
                        region = image_data[y:y+h, x:x+w, :]
                        if region.shape[2] == 1:
                            region = np.stack([region[:,:,0]] * 3, axis=-1)
                        elif region.shape[2] >= 3:
                            region = region[:,:,:3]
                else:
                    # Higher dimensional, take first slice
                    region = image_data[0, 0, 0, y:y+h, x:x+w] if len(image_data.shape) == 5 else image_data[0, y:y+h, x:x+w]
                
                # Normalize to 0-255 if needed
                if region.dtype != np.uint8:
                    if region.max() > 255:
                        region = (region / region.max() * 255).astype(np.uint8)
                    else:
                        region = region.astype(np.uint8)
                
                # Ensure RGB
                if len(region.shape) == 2:
                    region = np.stack([region] * 3, axis=-1)
                
                return Image.fromarray(region)
            else:
                # Fallback to page-based reading
                page = tif.pages[0]
                region = page.asarray()[y:y+h, x:x+w]
                if len(region.shape) == 2:
                    region = np.stack([region] * 3, axis=-1)
                return Image.fromarray(region.astype(np.uint8))
    
    def get_thumbnail(self, size):
        """
        Get a thumbnail of the image.
        size: (width, height) tuple
        """
        import tifffile
        with tifffile.TiffFile(self.image_path) as tif:
            series = tif.series[0] if tif.series else None
            if series:
                # Use lowest resolution level if available
                level = series.levels[-1] if len(series.levels) > 1 else series.levels[0]
                image_data = level.asarray()
            else:
                page = tif.pages[0]
                image_data = page.asarray()
            
            # Handle dimension order (same as read_region)
            if len(image_data.shape) == 2:
                img = image_data
            elif len(image_data.shape) == 3:
                if image_data.shape[0] < 10:
                    img = image_data[0] if image_data.shape[0] == 1 else np.transpose(image_data[:3], (1, 2, 0))
                else:
                    img = image_data[:,:,0] if image_data.shape[2] == 1 else image_data[:,:,:3]
            else:
                img = image_data[0, 0, 0] if len(image_data.shape) == 5 else image_data[0]
            
            if img.dtype != np.uint8:
                if img.max() > 255:
                    img = (img / img.max() * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=-1)
            
            pil_img = Image.fromarray(img)
            return pil_img.resize(size, Image.LANCZOS)


class OMEZarrSlideAdapter:
    """
    Adapter class to make OME-Zarr images work with openslide-like interface.
    Uses zarr library to read OME-Zarr files.
    """
    def __init__(self, image_path):
        try:
            import zarr
        except ImportError:
            raise ImportError("zarr library is required for OME-Zarr support. Install with: pip install zarr")
        
        self.image_path = image_path
        # OME-Zarr can be a directory or a file
        self.zarr_group = zarr.open(image_path, mode='r')
        
        # Try to find image data in OME-Zarr structure
        # OME-Zarr typically has structure: /0/0/0 for multiscale images
        self.level_dimensions = []
        self.level_downsamples = [1]
        
        # Common OME-Zarr patterns
        if '0' in self.zarr_group:
            # Try multiscale structure
            scale0 = self.zarr_group['0']
            if '0' in scale0:
                scale00 = scale0['0']
                if '0' in scale00:
                    # Found image data
                    level0 = scale00['0']
                    shape = level0.shape
                    # OME-Zarr typically has (Y, X) or (C, Y, X) or (T, C, Z, Y, X)
                    if len(shape) >= 2:
                        height, width = shape[-2], shape[-1]
                        self.level_dimensions.append((width, height))
                    else:
                        raise ValueError("Unable to determine image dimensions from OME-Zarr")
                else:
                    # Try alternative structure
                    level0 = scale00
                    shape = level0.shape
                    if len(shape) >= 2:
                        height, width = shape[-2], shape[-1]
                        self.level_dimensions.append((width, height))
            else:
                # Single level structure
                level0 = scale0
                shape = level0.shape
                if len(shape) >= 2:
                    height, width = shape[-2], shape[-1]
                    self.level_dimensions.append((width, height))
        else:
            # Try root level
            shape = self.zarr_group.shape
            if len(shape) >= 2:
                height, width = shape[-2], shape[-1]
                self.level_dimensions.append((width, height))
            else:
                raise ValueError("Unable to determine image dimensions from OME-Zarr")
        
        # Try to find additional resolution levels
        for i in range(1, 10):  # Check up to 10 levels
            try:
                if str(i) in self.zarr_group:
                    scale_i = self.zarr_group[str(i)]
                    if '0' in scale_i and '0' in scale_i['0']:
                        level_i = scale_i['0']['0']
                        shape = level_i.shape
                        if len(shape) >= 2:
                            height, width = shape[-2], shape[-1]
                            self.level_dimensions.append((width, height))
                            base_width = self.level_dimensions[0][0]
                            downsample = base_width / width
                            self.level_downsamples.append(int(downsample))
            except:
                break
        
        # Default properties
        self.base_magnification = 10
        self.properties = {
            openslide.PROPERTY_NAME_OBJECTIVE_POWER: '10',
            openslide.PROPERTY_NAME_MPP_X: '1.0',
            openslide.PROPERTY_NAME_MPP_Y: '1.0'
        }
        
    @property
    def dimensions(self):
        return self.level_dimensions[0]
    
    def _get_level_array(self, level):
        """Get the zarr array for a specific level"""
        import zarr
        level_idx = min(level, len(self.level_dimensions) - 1)
        
        # Reopen to get fresh handle
        zarr_group = zarr.open(self.image_path, mode='r')
        
        if level_idx == 0:
            # Level 0: try /0/0/0 structure
            if '0' in zarr_group and '0' in zarr_group['0'] and '0' in zarr_group['0']['0']:
                return zarr_group['0']['0']['0']
            elif '0' in zarr_group:
                return zarr_group['0']
            else:
                return zarr_group
        else:
            # Other levels: try /level/0/0 structure
            level_str = str(level_idx)
            if level_str in zarr_group and '0' in zarr_group[level_str] and '0' in zarr_group[level_str]['0']:
                return zarr_group[level_str]['0']['0']
            elif level_str in zarr_group:
                return zarr_group[level_str]
            else:
                # Fallback to level 0
                return self._get_level_array(0)
    
    def read_region(self, location, level, size):
        """
        Read a region from the OME-Zarr image.
        location: (y, x) tuple to match openslide convention (row, col)
        size: (width, height) tuple
        """
        y, x = location
        w, h = size
        
        level_idx = min(level, len(self.level_dimensions) - 1)
        level_width, level_height = self.level_dimensions[level_idx]
        
        # Ensure we don't go out of bounds
        x = max(0, min(x, level_width - 1))
        y = max(0, min(y, level_height - 1))
        w = min(w, level_width - x)
        h = min(h, level_height - y)
        
        # Get the zarr array for this level
        zarr_array = self._get_level_array(level_idx)
        image_data = zarr_array[:]  # Read full array (could be optimized for large files)
        
        # Handle different dimension orders
        if len(image_data.shape) == 2:
            region = image_data[y:y+h, x:x+w]
        elif len(image_data.shape) == 3:
            if image_data.shape[0] < 10:  # Likely (C, Y, X)
                if image_data.shape[0] >= 3:
                    region = np.transpose(image_data[:3, y:y+h, x:x+w], (1, 2, 0))
                else:
                    region = np.stack([image_data[0, y:y+h, x:x+w]] * 3, axis=-1)
            else:  # Likely (Y, X, C)
                region = image_data[y:y+h, x:x+w, :]
                if region.shape[2] == 1:
                    region = np.stack([region[:,:,0]] * 3, axis=-1)
                elif region.shape[2] >= 3:
                    region = region[:,:,:3]
        else:
            # Higher dimensional
            region = image_data[0, 0, 0, y:y+h, x:x+w] if len(image_data.shape) == 5 else image_data[0, y:y+h, x:x+w]
        
        # Normalize to 0-255 if needed
        if region.dtype != np.uint8:
            if region.max() > 255:
                region = (region / region.max() * 255).astype(np.uint8)
            else:
                region = region.astype(np.uint8)
        
        # Ensure RGB
        if len(region.shape) == 2:
            region = np.stack([region] * 3, axis=-1)
        
        return Image.fromarray(region)
    
    def get_thumbnail(self, size):
        """
        Get a thumbnail of the image.
        size: (width, height) tuple
        """
        # Use lowest resolution level if available
        level_idx = len(self.level_dimensions) - 1 if len(self.level_dimensions) > 1 else 0
        zarr_array = self._get_level_array(level_idx)
        image_data = zarr_array[:]
        
        # Handle dimension order
        if len(image_data.shape) == 2:
            img = image_data
        elif len(image_data.shape) == 3:
            if image_data.shape[0] < 10:
                img = image_data[0] if image_data.shape[0] == 1 else np.transpose(image_data[:3], (1, 2, 0))
            else:
                img = image_data[:,:,0] if image_data.shape[2] == 1 else image_data[:,:,:3]
        else:
            img = image_data[0, 0, 0] if len(image_data.shape) == 5 else image_data[0]
        
        if img.dtype != np.uint8:
            if img.max() > 255:
                img = (img / img.max() * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)
        
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        
        pil_img = Image.fromarray(img)
        return pil_img.resize(size, Image.LANCZOS)


def open_slide(image_path, png_mode=False):
    """
    Open a slide/image file using the appropriate adapter.
    Auto-detects file type and returns appropriate adapter.
    
    Args:
        image_path: Path to the image file
        png_mode: If True, force PNG mode
    
    Returns:
        Slide adapter object (openslide, PNG, OME-TIFF, or OME-Zarr)
    """
    if png_mode:
        return PNGSlideAdapter(image_path)
    
    # Auto-detect file type based on extension
    image_path_lower = image_path.lower()
    
    if image_path_lower.endswith('.png'):
        return PNGSlideAdapter(image_path)
    elif image_path_lower.endswith(('.ome.tiff', '.ome.tif', '.ometiff')):
        return OMETIFFSlideAdapter(image_path)
    elif image_path_lower.endswith(('.ome.zarr', '.zarr')) or os.path.isdir(image_path):
        # Check if directory is a zarr store
        try:
            import zarr
            # Try to open as zarr to verify
            test_zarr = zarr.open(image_path, mode='r')
            if hasattr(test_zarr, 'keys') or hasattr(test_zarr, 'shape'):
                return OMEZarrSlideAdapter(image_path)
        except:
            pass
        # If not zarr, fall through to openslide
    
    # Try openslide for standard WSI formats
    try:
        return openslide.OpenSlide(image_path)
    except openslide.OpenSlideUnsupportedFormatError:
        # If openslide fails, try OME-TIFF as fallback
        if image_path_lower.endswith(('.tiff', '.tif')):
            try:
                return OMETIFFSlideAdapter(image_path)
            except:
                raise ValueError(f"Unable to open file: {image_path}. Supported formats: WSI (via openslide), PNG, OME-TIFF, OME-Zarr")
        else:
            raise ValueError(f"Unable to open file: {image_path}. Supported formats: WSI (via openslide), PNG, OME-TIFF, OME-Zarr")


def patching(dims, step, tile_dim):
    y_dim,x_dim=dims
    for y in range(0, y_dim, step):
        for x in range(0, x_dim, step):
            x_new = x_dim-tile_dim if x+tile_dim>x_dim else x
            y_new = y_dim-tile_dim if y+tile_dim>y_dim else y
            yield x_new, y_new


def get_transform(image):
    image=image.convert('RGB')
    transform = T.ToTensor()
    n = T.Normalize(
        (0.7486, 0.5743, 0.7222),
        (0.0126, 0.0712, 0.0168))
    image = transform(image)
    image = n(image)
    return image


def predict(model, tile, thold, args, feature="gc"):
    
    model.to(device)
    tile=(get_transform(tile).unsqueeze(0)).to(device)
    prediction=model(tile)
    probs=F.softmax(prediction,1)
                
    probs=(probs[0][1,:,:].cpu().detach().numpy())
    pred = probs.copy()*255
    pred=pred.astype(np.uint8)
    new_dim=(args.tile_dim//args.downsample,args.tile_dim//args.downsample) 
    pred=cv2.resize(pred, new_dim, interpolation = cv2.INTER_AREA) 
    probs=cv2.resize(probs, new_dim, interpolation = cv2.INTER_AREA)

    label = 255 if feature=="gc" else 128
    pred[pred<=thold]=0
    pred[pred>thold]=label
    #probs[probs>255]=255
    return pred, probs


def get_segmentation(slide,model_gc,model_sinus,args, is_png=False, is_ome=False):

    if is_png or is_ome:
        # For PNG/OME at 10x, we work directly with the image dimensions
        ds = 1  # No downsampling needed for PNG/OME at 10x
        level = 0
        format_name = "PNG" if is_png else "OME"
        print(f'{format_name} mode: Working at 10x magnification')
    else:
        ds = int(int(args.base_mag) / 10)
        ds_factors = [int(d) for d in slide.level_downsamples]
        level = ds_factors.index(ds)
        print(f'Downsample: {ds} \nLevel: {level}')

    margin=int((args.tile_dim-args.stride)/2)
    wsi_dims=slide.level_dimensions[level] 

    if is_png or is_ome:
        # For PNG/OME, use the full resolution for canvas (no downsampling)
        canvas_level = 0
        canvas_dims = slide.level_dimensions[0]
        args.downsample = 1
    else:
        if 32 in ds_factors:
            canvas_level = ds_factors.index(32)
        else:
            canvas_level = ds_factors.index(ds_factors[-1])

        canvas_dims = slide.level_dimensions[canvas_level]
        args.downsample = int(wsi_dims[0] / canvas_dims[0])

    c=Canvas(canvas_dims[1], canvas_dims[0])
    if args.prob_maps:
        c_sinus = Canvas(canvas_dims[1], canvas_dims[0])
        c_gc = Canvas(canvas_dims[1], canvas_dims[0])
    print('Segmenting...')
    for x, y in patching(wsi_dims, args.stride, args.tile_dim):
        try:
            if is_png or is_ome:
                # For PNG/OME, coordinates are already at the correct level
                # Match the coordinate order from WSI code (y, x)
                tile = slide.read_region((y, x), level, (args.tile_dim, args.tile_dim))
            else:
                tile = slide.read_region((
                    y*ds,x*ds),
                    level,
                    (args.tile_dim,args.tile_dim)
                )
        except (openslide.lowlevel.OpenSlideError, Exception) as e:
            print(e)
            return None
            
        if model_gc is not None:
            gc_thold = int(255*args.gc_threshold)
            gc_pred,gc_probs = predict(model_gc, tile, gc_thold, args, "gc")
        if model_sinus is not None:
            sinus_thold = int(255*args.sinus_threshold)
            sinus_pred,sinus_probs = predict(model_sinus, tile, sinus_thold, args, "sinus")
        if (model_gc is not None) and (model_sinus is not None):
            pred=gc_pred.astype(np.float32)+sinus_pred.astype(np.float32)
            if max(pred.ravel().tolist())>255:
                pred[pred==383]=255
        elif (model_gc is None) and (model_sinus is not None):
            pred=sinus_pred
        elif (model_gc is not None) and (model_sinus is None):
            pred=gc_pred
        else:
            print('No models loaded')
        
        stitch(
            c,
            pred, 
            int(x//args.downsample), 
            int(y//args.downsample), 
            canvas_dims[0],#h,
            canvas_dims[1],#w
            int(args.tile_dim/args.downsample),
            int(args.stride/args.downsample), 
            int(margin/args.downsample)
        )
        
        if args.prob_maps:
            stitch(
                c_sinus,
                sinus_probs, 
                int(x//args.downsample), 
                int(y//args.downsample), 
                canvas_dims[0],#h,
                canvas_dims[1],#w
                int(args.tile_dim/args.downsample),
                int(args.stride/args.downsample), 
                int(margin/args.downsample)
            )
            
            stitch(
                c_gc,
                gc_probs, 
                int(x//args.downsample), 
                int(y//args.downsample), 
                canvas_dims[0],#h,
                canvas_dims[1],#w
                int(args.tile_dim/args.downsample),
                int(args.stride/args.downsample), 
                int(margin/args.downsample)
            )
    
    if args.prob_maps:
        gc_prob_map = c_gc.canvas
        sinus_prob_map = c_sinus.canvas
        print(np.unique(sinus_prob_map))    
    else:
        gc_prob_map = None
        sinus_prob_map = None

    return c.canvas.astype(np.uint8), gc_prob_map, sinus_prob_map


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument(
        '-gm', 
        '--germinal_model',
        default=None,
        help='path to trained torch GC model'
    )
    ap.add_argument(
        '-sm', 
        '--sinus_model',
        default=None,
        help='path to trained torch sinus model'
    )
    ap.add_argument(
        '-wp',
        '--wsi_path',
        required=True,
        help='path to WSIs'
    )
    ap.add_argument(
        '-sp',
        '--save_path',
        required=True,
        help='directory to save results'
    )
    ap.add_argument(
        '-gt',
        '--gc_threshold',
        default=0.9,
        help='gc model prediction threshold'
    )
    ap.add_argument(
        '-st',
        '--sinus_threshold',
        default=0.9,
        help='sinus model prediction threshold'
    )
    #ap.add_argument(
        #'-bm',
        #'--base_level',
        #default="40",
        #help='WSI base magnification level'
    #)
    ap.add_argument(
        '-ts',
        '--tile_dim',
        default=1600,
        help='dimensions of tiles (tile_sizextile_size)'
    )
    ap.add_argument(
        '-ss',
        '--stride',
        default=600,
        help='size of stride for stepping across WSI'
    )
    ap.add_argument(
        '-ds',
        '--downsample',
        default=8,
        help='downsample size'
    )
    ap.add_argument(
        '-pm',
        '--prob_maps',
        default=True,
        help='output of individual feature probability maps'
    )
    ap.add_argument(
        '--png_mode',
        action='store_true',
        help='Enable PNG input mode (assumes PNG files are at 10x magnification)'
    )
    args=ap.parse_args()
    print('Initiating.....',flush=True)

    torch.set_grad_enabled(False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    #device2 =torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

    print("Loading models....",flush=True)

    if args.germinal_model is not None:
        model_gc = msunet_gc(3,2)
        model_gc.load_state_dict(torch.load(args.germinal_model,map_location='cpu'))
        print('loading GC model')
    else:
        model_gc=None

    if args.sinus_model is not None:
        model_sinus = msunet_sinus(3,2)
        model_sinus.load_state_dict(torch.load(args.sinus_model,map_location='cpu'))
        print('loading sinus model')
    else:
        model_sinus=None

    # Filter image paths based on mode
    if args.png_mode:
        image_paths = [f for f in glob.glob(os.path.join(args.wsi_path,'*')) 
                      if f.lower().endswith('.png')]
    else:
        image_paths = glob.glob(os.path.join(args.wsi_path,'*'))
    
    print('num images:{}'.format(len(image_paths)),flush=True)
    durations = []
    errors = []
    for i in range(len(image_paths)):
        image_path=image_paths[i]
        image_name=os.path.basename(image_path)
        
        # Auto-detect file type and open with appropriate adapter
        try:
            slide = open_slide(image_path, png_mode=args.png_mode)
            
            # Determine if it's PNG or OME format
            is_png_format = args.png_mode or (hasattr(slide, 'base_magnification') and 
                                             image_path.lower().endswith('.png'))
            is_ome_format = (hasattr(slide, 'base_magnification') and 
                           (image_path.lower().endswith(('.ome.tiff', '.ome.tif', '.ometiff', '.ome.zarr', '.zarr')) or
                            isinstance(slide, (OMETIFFSlideAdapter, OMEZarrSlideAdapter))))
            
            if is_png_format:
                print(f'PNG Image:{image_name}',flush=True)
                print(f'Dims: {slide.dimensions}')
                args.base_mag = 10  # PNG assumed to be at 10x
                print(f'Base mag: {args.base_mag} (PNG mode)')
            elif is_ome_format:
                format_type = "OME-TIFF" if isinstance(slide, OMETIFFSlideAdapter) else "OME-Zarr"
                print(f'{format_type} Image:{image_name}',flush=True)
                print(f'Dims: {slide.dimensions}')
                args.base_mag = getattr(slide, 'base_magnification', 10)
                print(f'Base mag: {args.base_mag} ({format_type} mode)')
            else:
                print(f'WSI Slide:{image_name}',flush=True)
                print(f'Dims: {slide.dimensions}')   
                args.base_mag = slide.properties[
                    openslide.PROPERTY_NAME_OBJECTIVE_POWER]
                print(f'Base mag: {args.base_mag}')
        except Exception as e:
            print(f'Error opening {image_name}: {e}')
            errors.append(image_name)
            continue
        
        start = time.time()
        pred_mask, gc_probs, sinus_probs = get_segmentation(
            slide,model_gc,model_sinus,args, is_png=is_png_format, is_ome=is_ome_format
        )

        if pred_mask is None:
            print(f'{image_name} is corrupted')
            errors.append(image_name)
            continue

        done = time.time()
        elapsed = done - start
        durations.append(elapsed)
        print(f'Prediction time: {elapsed}')
         
        td = TissueDetect(slide)
        contours = td._generate_tissue_contour()
        image = td.tissue_thumbnail
        
        mask_test = ln_post_processing(pred_mask, contours, labels=[128, 255])

        cv2.imwrite(os.path.join(args.save_path,image_name+'_predmask.png'),pred_mask) 
        cv2.imwrite(os.path.join(args.save_path,image_name+'_filteredmask.png'),mask_test) 
        cv2.imwrite(os.path.join(args.save_path,image_name+'_wsithumb.png'),image)  
        cv2.imwrite(os.path.join(args.save_path,image_name+'_sinusprobs.png'),sinus_probs) 
        cv2.imwrite(os.path.join(args.save_path,image_name+'_gcprobs.png'),gc_probs) 

    print(f'Finished segmenting {len(image_paths)} WSI')
    print(f'Average prediction duration: {np.mean(durations)}')

    err_df = pd.DataFrame({'errors': errors})
    err_df.to_csv(os.path.join(args.save_path,'errors.csv'))
