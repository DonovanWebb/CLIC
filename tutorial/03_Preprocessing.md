# Preprocessing

Before conversion to sinograms image can be preprocessed to improve performance of the CLIC algorithm. This can involve a number of different processes:

- Frequency filtering to remove high and low frequency information. 
- Image downscaling to reduce image information and improve computation time.
- Particle centering.
- CTF correction.
- Tightmasking to remove information in the background.

## Frequency filtering

Frequency filtering is a common practice in electron microscopy and involves the removal of high and/or low frequency information from an image. 

In CLIC two different methods are provided to perform filtering: Butterworth filtering (default) and Gaussian filtering. Method can be specified using the `--filter-method` option.  

To filter out high frequencies the `--lowpass` option can be specified. 

To filter out low frequencies the `--highpass` option can be specified. 

If neither of these options are provided no filtering is performed. 

Please note `--lowpass` and `--highpass` options should be specified in Å. You should also ensure that the `--pixel-size` option is correctly set. by default this is set to 1Å. In the below example, lowpass filtering has been set to 10Å and the highpass has been set to 50Å. 

### Command 1
```bash
clic-run --dataset path/to/particle_dir --num 2000 --model UMAP --lowpass 10 --highpass 50 --comps 3 --gpu --clusters 3
```

## Image downscaling

Image downscaling is performed to reduce the sizes of images before they are input into the algorithms. The downscaling can be specified using the `--downscale` option. Suggested image size for input into CLIC is no more than 256x256 pixels. If your images are larger than this you should use downscaling. The value indicated after the 
`--downscale` indicate the pixel size of the downscaled image (i.e. specifying 128 results in a 128x128 px image).

## Particle centering and CTF correction

If a STAR file is provided with the particle images containing defocus and origin information (such as the one produced by 2d classification in RELION), Then recentering and CTF correction can be performed. These can be specified using the `--centre-particles` and `--apply-ctf-correction` options respectively. 

## Tightmasking.

Tightmasking is an procedure under development in which the image around the particle is flatten. The tightmasking procedure involves generation of a mask by heavily lowpass filtering the image and binarising the image based on how much pixel intensity deviates from the mean. It may improve clustering results by removing background information. It can be used by calling the `--tightmask` option.