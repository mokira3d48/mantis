# The sources used by this project

This file lists every source that the project uses, with its licence. The project does not use any resource that is published under a licence for non-commercial use only. One point remains open, because the licence of the dataset is unknown.

```
   DATA                    SOFTWARE                  IDEAS
   NumPR pictures          Python libraries          published methods
        |                        |                        |
        |                        v                        |
        +------------->  the code of this project  <------+
                                 |
                                 v
                         the trained model
                         (it learns from the data, so the licence
                          of the data matters for the model too)
```

*Figure 1. Three kinds of sources feed the project.*

We begin with the data, because it is the most important point.

## 1. The data

| Source | Where it is | Licence | How we use it |
|---|---|---|---|
| NumPR, pictures of number plates with their labels. | It is in `/home/dr_mokira/Datasets/NumPR`. | **No licence was found.** | It trains, validates and tests the model. |

We looked for a licence file in the folder and inside the archive `numpr.zip`, and we found none. We also found no copyright note inside the pictures that could be read. The names of many files contain `.rf.`, which suggests an export made with the Roboflow tool, but this does not tell us the licence.

**You should confirm the origin and the licence of these pictures before any commercial use.** The pictures show number plates, so the rules about personal data may also apply.

Now that the data is described, let us look at the software.

## 2. The software libraries

All these libraries have licences that allow commercial use.

| Library | Version | Licence | How we use it |
|---|---|---|---|
| PyTorch | 2.14.0 | It is mainly BSD-3-Clause, with Apache-2.0 parts. | It builds and trains the network. |
| torchvision | 0.29.0 | BSD | It removes double boxes (`nms`). |
| NumPy | 2.2.6 | BSD | It computes the cleaning, the changes and the measures. |
| Pillow | 12.3.0 | MIT-CMU | It reads and moves the pictures. |
| PyYAML | 6.0.3 | MIT | It reads the settings. |
| tqdm | 4.70.1 | MPL-2.0 and MIT | It draws the progress bars. |
| torchinfo | 1.8.0 | MIT | It shows the table of the layers. |
| Matplotlib | 3.10.9 | It has its own licence, based on the PSF licence. | It draws the curves. |
| Loguru | 0.7.3 | MIT | It writes the messages. |
| pytest | 9.1.1 | MIT | It runs the tests. |

The labels of the graphs use the **DejaVu** fonts, which come with Matplotlib. Their licence, in the file `LICENSE_DEJAVU` of the library, is free and allows commercial use.

The names written on the pictures use the **Aileron** font of Sora Sagano, which comes inside Pillow. It is published under CC0-1.0, which allows commercial use, according to [Font Squirrel](https://www.fontsquirrel.com/fonts/aileron) and [Fontsource](https://fontsource.org/fonts/aileron/about). We found these pages by a web search and did not read the licence file of the author.

PyTorch comes in one version for each kind of graphics card. To check the install commands of the [Makefile](../Makefile), we read the package lists of PyTorch, such as the list for [ROCm 7.2](https://download.pytorch.org/whl/rocm7.2/torch/).

The libraries give us tools, and the next section gives the origin of the ideas.

## 3. The published methods

We use only the **ideas** of these works. We copied no code and no text from them. The references were written from memory, without opening the documents during this work, so please check a reference before you quote it.

| Idea | Reference | Where it appears |
|---|---|---|
| A character is found by its centre on a heat map. | Zhou, Wang and Krähenbühl, *Objects as Points*, 2019, arXiv:1904.07850. | `src/decode.py`, `src/losses.py` |
| The soft spots and the loss of the centres are used. | Law and Deng, *CornerNet*, 2018, arXiv:1808.01244. | `src/losses.py` |
| Easy cases receive less weight (focal loss). | Lin and others, *Focal Loss for Dense Object Detection*, 2017, arXiv:1708.02002. | `src/losses.py` |
| Convolutions are separable in depth. | Howard and others, *MobileNets*, 2017, arXiv:1704.04861. | `src/model.py` |
| Views of several sizes are added together. | Lin and others, *Feature Pyramid Networks*, 2016, arXiv:1612.03144. | `src/model.py` |
| The maps are normalised. | Ioffe and Szegedy, *Batch Normalization*, 2015, arXiv:1502.03167. | `src/model.py` |
| The optimiser is AdamW. | Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, 2017, arXiv:1711.05101. | `src/engine.py` |
| The learning rate follows a cosine. | Loshchilov and Hutter, *SGDR*, 2016, arXiv:1608.03983. | `src/engine.py` |
| The names are smoothed. | Szegedy and others, *Rethinking the Inception Architecture*, 2015, arXiv:1512.00567. | `src/losses.py` |
| A smooth copy of the model is kept. | Tarvainen and Valpola, *Mean Teachers*, 2017, arXiv:1703.01780. | `src/engine.py` |
| A threshold uses the mean of each area. | Bradley and Roth, *Adaptive Thresholding Using the Integral Image*, 2007. | `src/preprocess.py` |
| The contrast of each small area is strengthened, with a limit (CLAHE). | Zuiderveld, *Contrast Limited Adaptive Histogram Equalization*, in *Graphics Gems IV*, 1994. | `src/preprocess.py` |
| Small breaks in the strokes are filled by a dilation and an erosion (morphological closing). | Serra, *Image Analysis and Mathematical Morphology*, 1982. | `src/preprocess.py` |
| The grain is removed and the edges are kept (bilateral filter). | Tomasi and Manduchi, *Bilateral Filtering for Gray and Color Images*, 1998. | `src/preprocess.py` |
| A blurred copy is taken away to sharpen the edges (unsharp masking). It is an old method of photography; we use its simplest form. | Polesel, Ramponi and Mathews, *Image Enhancement via Adaptive Unsharp Masking*, 2000. | `src/preprocess.py` |
| The edges of a picture are found with the Sobel operator. | Sobel and Feldman, *A 3x3 Isotropic Gradient Operator for Image Processing*, a talk of 1968. | `src/preprocess.py` |
| A pixel is compared with the mean and the spread of its area (local contrast). | Jarrett and others, *What is the Best Multi-Stage Architecture for Object Recognition?*, 2009. | `src/preprocess.py` |
| A layer is widened without changing its answers. | Chen, Goodfellow and Shlens, *Net2Net*, 2015, arXiv:1511.05641. | `src/transfer.py` |
| A neuron which never fires gets new numbers, and nothing listens to it at first. | Sokar and others, *The Dormant Neuron Phenomenon in Deep Reinforcement Learning*, 2023, arXiv:2302.12902. | `src/transfer.py` |
| Some neurons are switched off at random during the training (dropout). | Srivastava and others, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, 2014. | `src/model.py` |
| A silent neuron still passes a small share of its number (leaky ReLU). | Maas, Hannun and Ng, *Rectifier Nonlinearities Improve Neural Network Acoustic Models*, 2013. | `src/model.py` |
| Several cells around a centre learn its box, so the training is faster. We use the idea in a simpler form. | Liu and others, *Training-Time-Friendly Network for Real-Time Object Detection*, 2020, arXiv:1909.00700. | `src/losses.py` |
| A picture may be read a second time, in a changed form, when the model is used. The first paper averages several readings; we keep only the surer one. | Krizhevsky, Sutskever and Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, 2012. | `src/reading.py` |
| The mAP is measured as for COCO. | Lin and others, *Microsoft COCO*, 2014, arXiv:1405.0312. | `src/metrics.py` |

The project also follows its own documents, which are [context.md](context.md) and [specs.md](specs.md). The order of the cleaning steps and their values come from the picture [denoising.png](../denoising.png) and from a short piece of OpenCV code, which were both given to the project. We wrote these steps with NumPy, so that they behave like those of [OpenCV](https://opencv.org), and we copied no code. To check them, we compared their results with OpenCV 5.0 (Apache-2.0 licence), which was already installed for another project on the computer. The project does not use OpenCV.

The code is now covered, so let us turn to the page that presents the project.

## 4. The sources of the README

| Source | Licence | How we use it |
|---|---|---|
| The file `readme_template_indextts.md`, a copy of the README of [IndexTTS](https://github.com/index-tts/index-tts). | It is the "bilibili Model Use License Agreement", a custom licence. According to a [licence database](https://scancode-licensedb.aboutcode.org/bilibili-model-ula-2025-09-09.html) and other pages found by a web search, it allows commercial use under conditions. We did not read the licence itself. | [README.md](../README.md) follows the order of its sections and the style of its headings. We copied no sentence, picture, number or code. |
| The badges drawn by the [shields.io](https://shields.io) service. | The service is published under CC0-1.0, as far as we remember. | The top of the README shows three badges. |
| The tool **uv**. | It is MIT or Apache-2.0, as far as we remember. | The README and the Makefile use it to install the libraries. |

The picture `docs/assets/demo.png` was drawn by this project with the DejaVu font, and it shows an answer of our own model. The graph `docs/assets/validation_scores.png` comes from one of our trainings.

To finish, here are the sources that the project names but does **not** use.

## 5. The sources that are not used

- **Pretrained weights of other people:** the project uses none. A new training can start from a model which this project trained before, on NumPR, so the open point about the licence of the data also applies to it.
- **MobileNetV4-Conv-S:** the [Makefile](../Makefile) can download these weights. They were learned on ImageNet, whose terms of access limit the pictures to non-commercial research. We advise you not to use them in this project.
- **EMNIST:** the specification proposes these handwritten characters for later. Check their terms before you add them.
- **COCO pictures:** we use the way of measuring, but none of the pictures.
