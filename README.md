# smuLymphNet

![](smuLymphNet.png)

This repository contains trained deep learning models to detect and quantify immune morphometric features (1. germinal centres (GCs); 2. sinuses) in lymph nodes on H&E-stained whole slide images (WSI) using multiscale fully convolutional networks trained on  breast cancer patients from Guy's hospital.

In order to use the scripts present in this repository, make sure that you are working in a python environment that satisfies the requirements of
`requirement.txt`.

**Note for OME format support:** OME-TIFF and OME-Zarr support requires additional libraries (`tifffile` and `zarr`) which are included in `requirements.txt`. These are automatically installed when installing requirements.

## Pipeline summary 

1. Trained germinal centre and sinus segmentation PyTorch models
2. Inference pipeline: generates entire WSI segmentation mask
3. Quantification pipeline:


## 1. Models

The trained pytorch models for germinal centre and sinus segmentation at 10x magnification are under the ./models folder.

1. gc_multi.pth: germinal centre segmentation
2. sinus_multi.pth: sinus segmentation

## 2. Inference

Performs segmentation on WSIs at 10x magnification using trained multiscale U-Net germinal centre and sinus models. WSIs should be placed in a single directory. 

**Supported input formats:**
- **WSI formats** (via openslide): .svs, .tif, .ndpi, .vms, .vmu, .scn, .mrxs, .tiff
- **PNG files** at 10x magnification (use `--png_mode` flag)
- **OME-TIFF files** (.ome.tiff, .ome.tif, .ometiff) - automatically detected
- **OME-Zarr files** (.ome.zarr, .zarr directories) - automatically detected

Note: OME-TIFF and OME-Zarr formats are automatically detected and do not require openslide. PNG files require the `--png_mode` flag.

Base magnification level of WSIs should be set. Ideally needs a single GPU for inference. Can perform segmentation of each model individually by not setting the path to either one or perfom combined segmentation by setting both paths.

Example usage (WSI files):

```python
python ./src/inference.py -wp /folder/with/wsi -sp /output_folder/ -gm /models/gc_multi.pth -sm /models/sinus_multi.pth
```

Example usage (PNG files at 10x magnification):

```python
python ./src/inference.py -wp /folder/with/png_images -sp /output_folder/ -gm /models/gc_multi.pth -sm /models/sinus_multi.pth --png_mode
```

Example usage (OME-TIFF or OME-Zarr files - automatically detected):

```python
python ./src/inference.py -wp /folder/with/ome_files -sp /output_folder/ -gm /models/gc_multi.pth -sm /models/sinus_multi.pth
```

Arguments as follows.

* `wp`: `str`, the path to the folder containing WSIs, PNG files (with `--png_mode`), or OME-TIFF/OME-Zarr files (auto-detected).
* `sp` :`str`, path to folder to save down segmentation masks.
* `gm`: `str` path of trained pytorch germinal multiscale model
* `sm`: `str` path of trained pytorch sinus multiscale model
* `gt`: `float` threshold for germinal prediction
* `st`: `float` threshold for sinus prediction
* `bm`: `str` base magnification. Default='40'
* `td`: `int` tile dimensions for each tile extracted from WSI for prediction: Default=1600.
* `ss`: `int` stride for stepping across WSI: Default=600.
* `ds`: `int` downsample factor for reducing WSI dimensions. Default=10.
* `--png_mode`: `flag` Enable PNG input mode. When enabled, input files should be PNG images at 10x magnification.

To reduce patching effect at edges of each tile default arguments, stride and tile size can be experimented with for best results. Thresholds for determing class of each pixel can be varied to determine best segmentation results. Produces WSI segmentation mask and thumbnail of slides in output directory. 

## 3. Quantification

Once the segmentation masks have been generated, we can quantify the number, average area and average shape of GCs and the total normalised sinus area per detected lymph node in the WSIS. Path to WSIs and segmentation masks needs to be set.

```python
python ./src/quantify.py -wp /folder/with/wsi -mp /folder/with/segmentation_masks -sp /folder/to_save_output
```
 Arguments as follows:

* `wp`: `str`, the path to the folder containing original WSI (or of a single WSI).
* `mp` : `str`, the path to the folder containng the segmentation masks.
* `sp`: `str` the path to save outputs

This produces a csv file with quantification details for each lymph node. Thumbnails are produced for WSI with each lymph node labelled with an index.

## Data

The H&E-stained lymph node dataset will be publicly avaliable at https://registry.opendata.aws/GRAPE

## Credits

This repository contains the inference and quantification framework for the smuLymphNet framework from the paper:

Multiscale deep learning framework captures systemic immune features in lymph nodes predictive of triple negative breast cancer outcome in large-scale studies

If you find the code/data useful, please cite the above paper:

    @article {PMID:37230111,
	Title = {Multiscale deep learning framework captures systemic immune features in lymph nodes predictive of triple negative breast cancer outcome in large-scale studies},
	Author = {Verghese, Gregory and Li, Mengyuan and Liu, Fangfang and Lohan, Amit and Kurian, Nikhil Cherian and Meena, Swati and Gazinska, Patrycja and Shah, Aekta and Oozeer, Aasiyah and Chan, Terry and Opdam, Mark and Linn, Sabine and Gillett, Cheryl and Alberts, Elena and Hardiman, Thomas and Jones, Samantha and Thavaraj, Selvam and Jones, J Louise and Salgado, Roberto and Pinder, Sarah E and Rane, Swapnil and Sethi, Amit and Grigoriadis, Anita},
	DOI = {10.1002/path.6088},
	Month = {May},
	Year = {2023},
	Journal = {The Journal of pathology},
	ISSN = {0022-3417},
	URL = {https://doi.org/10.1002/path.6088}
	}


The pipeline was written by the [Cancer Bioinformatics][url_cb] group at [King's College London][url_kcl], UK and the MeDAL lab at ITT Bombay

Development and implementation by [Gregory Verghese](gregory.e.verghese@kcl.ac.uk), [Mengyuan Li](mengyuan.3.li@@kcl.ac.uk), [Nikhil Cherian](nikhilcherian30@gmail.com). 

Study concept and design [Gregory Verghese](gregory.verghese.@kcl.ac.uk), [Mengyuan Li](mengyuan.3.li@@kcl.ac.uk) and [Anita Grigoriadis](anita.grigoriadis@kcl.ac.uk).

[url_cb]: http://cancerbioinformatics.co.uk/
[url_kcl]: https://www.kcl.ac.uk/

