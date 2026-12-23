<div align="center">

# MANTIS

**A Small and Fast Model That Finds and Reads Characters in a Picture**

English | [Spécifications en français](docs/specs.md)

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![48.07 million operations](https://img.shields.io/badge/operations-48.07_M-2ea44f)

</div>

digic looks for every digit and every capital letter in a picture. It draws a box around each one that it finds and says which character it is. It is made for small computers, so it needs less than 50 million additions and multiplications for one picture. It does not try to find other objects, such as cars or people.

```
        A picture goes in.                       The answer comes out.

   +-------------------------+              +-------------------------+
   |                         |              |   +---+  +---+          |
   |      R     B            |              |   | R |  | B |          |
   |                         |    digic     |   +---+  +---+          |
   |          5     7        |  ========>   |        +---+  +---+     |
   |                         |              |        | 5 |  | 7 |     |
   |                         |              |        +---+  +---+     |
   +-------------------------+              +-------------------------+
                                                ^
                                                The box says WHERE.
                                                The name in the box says WHICH ONE.
```

*Figure 1. The model draws one box for each character and gives it a name.*

---

## 📖 A Few Words First

Before we go further, here are the words that this page uses often.

| Word | What it means |
|---|---|
| **Model** | It is a program whose behaviour is learned from examples. |
| **Box** | It is the upright rectangle around one character. |
| **Class** | It is one possible answer, such as `7` or `A`. |
| **Dataset** | It is a set of pictures, each with the correct answers. |
| **Training** | It is the time when the model learns from pictures. |
| **Validation** | It is a check during the training, on pictures that the model does not learn from. Here, they come from the test folder. |
| **Test** | It is the final check, on pictures that were never used before. |
| **Epoch** | It is one full pass through all the training pictures. |
| **Checkpoint** | It is a saved copy of the training, so that you can continue later. |
| **Parameter** | It is one number that the model learns. |
| **Layer** | It is one small step of calculation inside the model. |

Now that these words are clear, let us meet the model.

## 🗂️ Model Zoo

The project holds one model. No trained copy is delivered with the code, so you create it yourself by training.

| Model | Classes | Parameters | Operations per picture | Size of the saved file |
| :--- | :---: | :---: | :---: | :---: |
| **digic** with the NumPR settings | 62 outputs, of which 36 are learned (`0` to `9` and `A` to `Z`) | 60,555 | 48.07 million | about 300 KB |

The next drawing shows the path of one picture through the model, and the cost of each step.

```
  Your picture (any size)
         |
         v
  +-------------+   It turns the picture grey and cleans it at 128 x 128 pixels,
  |  Cleaning   |   which is the size that the network reads.      2.88 million
  +-------------+
         |
         v
  +-------------+   Four stages look for strokes, then curves,
  |  Backbone   |   then whole shapes.                            23.86 million
  +-------------+
         |
         v
  +-------------+   It mixes what the four stages saw into
  |    Neck     |   24 maps of 64 x 64 cells.                     12.19 million
  +-------------+
         |
         +------------------------------+
         |                              |
         v                              v
  +-------------+                +--------------+
  |  Box head   |  boxes         |  Classifier  |  It reads 9 points
  |  WHERE?     | -------------> |  WHICH ONE?  |  inside each box.
  +-------------+                +--------------+
    1.99 million                    6.83 million
         |                              |
         +--------------+---------------+
                        |
                        v
          Boxes with names. Boxes that cover each other are removed.

  Other small sums: 0.32 million.          TOTAL: 48.07 million
```

*Figure 2. The five parts of the model. One "million" means one million additions and multiplications.*

The classifier is counted for 128 characters, which is the most that the model returns. Each character costs about 53,000 operations, so a picture with 10 characters needs far less than the total above. You can check all these numbers with the command `python src/complexity.py`.

The box head uses one more idea to save operations. It needs the map of centres in every cell, but it needs the size of a box only where a centre was found.

```
   maps of the box head (64 x 64 cells)
        |
        +--> every cell   ----------->  1 number:  "Is there a centre here?"
        |
        +--> 128 cells at most ------>  4 numbers: the size and the correction
```

*Figure 3. The box head works in full only where it is useful.*

This saves 0.76 million operations, and the answers stay exactly the same.

Figure 2 shows the five parts, but each part is made of many layers. To see every one of them, run the following command. The training also prints this table when it starts.

```bash
.venv/bin/python src/architecture.py --config configs/numpr.yaml
```

The table is made by the [torchinfo](https://github.com/TylerYep/torchinfo) library, and it has one line for each layer. torchinfo receives a **real picture** of the validation group and its true boxes, through its argument `input_data`. So the command needs the dataset, and every size in the table is one that this picture really takes. The first line of the answer gives the name of the picture.

```
   first validation picture with a character
        |-- its ink view     [1, 1, 128, 128] --+
        |                                       +--> torchinfo(input_data) --> table
        `-- its true boxes   [7, 4] ------------+
```

*Figure 4. The data which makes the table.*

The next drawing explains how to read a line.

```
  Layer (type (var_name))   Input Shape        Output Shape       Param #    Kernel Shape
  └─Conv2d (0)              [1, 1, 128, 128]   [1, 8, 128, 128]   72         [3, 3]
       |                           |                  |            |            |
  the kind of layer           what goes in       what comes out   learned     the size of
  (a convolution)             1 picture,         1 picture,       numbers     the window
                              1 view (ink),      8 maps,          (parameters)
                              128 x 128          128 x 128
```

*Figure 5. How to read one line of the table of the layers.*

The lines are shifted to the right to show which layer is inside which part. In the lines of the classifier, `[7, 216]` means 7 boxes with 216 numbers for each box, because this picture holds 7 characters.

The table shows layers only. Two steps are not layers, so they have no line: the neck adds together the maps of its stages, and the classifier reads 9 points in each box. At the bottom, the table gives 60,555 parameters and, for this picture, 19.49 million "mult-adds". Do not compare this last number with the limit of 50 million. It counts a multiplication and its addition as one operation, and it leaves out the cleaning. The command `complexity.py` gives the full count.

With the model in mind, let us see what is new.

## 📣 News

- `2026/12/23` The model now works on pictures of 128 x 128 pixels, with 62 outputs and up to 128 characters.
- `2026/12/22` 🔥 We release the first version of the code.
  - It trains the model and checks it at the end of every epoch.
  - It saves a checkpoint at every epoch, deletes the old ones and keeps the best model.
  - It draws the curves at every epoch and the results of each new best model, and it runs a final test.

The next section shows the model at work.

## 🎬 Demos

<div align="center">

<img src="docs/assets/demo.png" width="480" alt="Seven red boxes with names on two lines of black characters. Three characters of the first line have no box of their own."/>

*Figure 6. A real answer of the former model, at 256 x 256, on a picture drawn by the computer.*

</div>

Each yellow label gives a name and a **score**, which tells how sure the model is, from 0 to 1. The model found all four characters of the second line. On the first line it found only `A`, `B` and `2`, and the box of the `2` is too wide.

This former model learned for only 47 epochs, and only from number plates. It had never seen this kind of clean page. The new model of 128 x 128 is not trained yet, so your own model will answer differently.

Now let us install the project on your computer.

## 🚀 Getting Started

The four steps below follow this path.

```
  1. Prerequisites  -->  2. Install  -->  3. Get the dataset  -->  4. Check
```

### 1. Prerequisites

You need the following things.

- You need a computer with Linux. The project was tested only on Linux.
- You need [uv](https://docs.astral.sh/uv/getting-started/installation/), a tool that installs Python and its libraries.
- You need a copy of this project folder. Open a terminal inside it, because **every command on this page starts from the root folder of the project**.
- You do not need a graphics card. If your computer has one, from Nvidia or from AMD, the training can use it, as the next part explains.

### 2. Install Dependencies

A **dependency** is a library that the project needs. If `make` is installed, one command does all the work.

```bash
make install
```

Without `make`, type these three commands instead.

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.14.0 torchvision==0.29.0 --index-url "https://download.pytorch.org/whl/cpu"
uv pip install --python .venv/bin/python -r requirements.txt
```

Both ways create a folder named `.venv`, which holds the Python and the libraries of this project. You do not need to activate it, because the commands below call `.venv/bin/python` directly.

Now suppose that your computer has a graphics card. A **graphics card**, or GPU, is a second chip which does many small computations at the same time. In that case, run **one** of these commands instead of `make install`. Both install the same version of PyTorch as `make install`, but built for your card.

```
  your computer has         type this command        PyTorch drives the card with
  -------------------       --------------------     ----------------------------
  no graphics card     -->  make install             (there is no card to drive)
  a card from Nvidia   -->  make cuda_install        CUDA
  a card from AMD      -->  make rocm_install        ROCm 7.2
```

These two commands create the folder `.venv` again. If your `.venv` already holds a PyTorch 2.14.0 which suits your card, you can keep it, because `requirements.txt` accepts it.

> [!IMPORTANT]
> The `Makefile` comes from another project named Mantis. Only the three install commands above and `make unit_tests` are useful here. Do **not** use `make backbone_weights`, because those weights were learned on ImageNet, whose pictures are limited to non-commercial research.

### 3. Get the Dataset

There is no model to download, but you need pictures to learn from. This project was built with **NumPR**, a set of pictures of number plates. The pictures are **not** part of the project, so ask the person who gave you the code for them.

The folder of the dataset must look like this.

```
  NumPR/
  |-- data.yaml              The list of the 36 names of the dataset.
  |-- train/                 Pictures to learn from (4965 files).
  |   |-- images/            plate_01.jpg, plate_02.jpg, ...
  |   `-- labels/            plate_01.txt, plate_02.txt, ...
  `-- test/                  Pictures to check and test the model (360 files).
      |-- images/
      `-- labels/
```

*Figure 7. Each picture has a text file with the same name.*

A **label** is the correct answer for one character. Each line of a text file is one label.

```
      10     0.25     0.40     0.08     0.30
      |      |        |        |        |
      |      |        |        |        `-- The height of the box.
      |      |        |        `----------- The width of the box.
      |      |        `-------------------- The centre, measured from the top.
      |      `----------------------------- The centre, measured from the left.
      `------------------------------------ The class number. Here, 10 means "A".

   The last four numbers are shares of the picture, from 0 to 1.
```

*Figure 8. How to read one line of a label file.*

Then open [configs/numpr.yaml](configs/numpr.yaml) and write the places of your files. A path may start with `~`, which means your home folder.

```yaml
data:
  classes_file: configs/characters.yaml
  train_data: "~/Datasets/NumPR/train"
  test_data: "~/Datasets/NumPR/test"
  val_from_test: 0.5
```

The file [configs/characters.yaml](configs/characters.yaml) lists the 62 characters that the model can name. A label gives the place of its character in this list, starting at 0. NumPR knows only the first 36 of them.

> [!NOTE]
> `train_data` and `test_data` each take exactly one folder. Both folders must number the classes in the same way.

There is no validation folder, so the code takes the validation pictures from the test folder. The setting `data.val_from_test` is the share that it takes, a number between 0 and 1. The final test uses only the other pictures, so it scores pictures that played no part in the choice of the model.

```
   train folder (4965 pictures)          test folder (360 pictures), val_from_test: 0.5
   +-------------------------------+     +----------------------+----------------------+
   |  Training: 4954 pictures      |     |  Validation: 180     |  Final test: 180     |
   +-------------------------------+     +----------------------+----------------------+
                                           used at each epoch     used once, at the end
```

*Figure 9. The three roles of the pictures. The numbers count the pictures which pass the filter below.*

Before the pictures take these roles, the program checks them. A **filter** leaves out the pictures which would teach the model something false. It runs at the start of the training, and at the start of the final test.

```
   one picture and its label file
                |
                v
   Is the picture damaged, or is there no label file? ------- yes --> left out
                | no
                v
   Is a label wrong? (not a number, unknown class, box
   outside the picture or without area, two classes for
   one character) ------------------------------------------- yes --> left out
                | no
                v
   Is the label file empty, while keep_empty is false? ------ yes --> left out
                | no
                v
   Is it a copy of a picture which is already kept? --------- yes --> left out
                | no
                v
              kept
```

*Figure 10. The questions that the filter asks about each picture.*

The answer is saved in a file named `cache.json`, one inside `train` and one inside `test`. A **cache** is a note of work which is already done. At the next start, the program reads this note instead of checking every picture again.

```
   train/cache.json
     "pictures"                  the paths of the pictures which work
     "left_out"                  the other pictures, each one with its reason
     "labels_without_picture"    the label files which belong to no picture
     "signature"                 a code which shows whether this note is up to date
```

The paths start inside the folder, such as `images/plate_01.jpg`. The program checks the pictures again when a picture or a label changes, when you change the filter setting, or when you delete the file. No picture and no label file is ever changed or deleted.

With the settings of the project, 11 training pictures are left out: 5 are damaged, 5 are copies and 1 has two classes for one character. All the test pictures are kept. If you set `data.filter.keep_empty` to `false`, the 21 training pictures and the 6 test pictures with an empty label file are also left out.

> [!NOTE]
> The test photos are shared between the validation and the final test before the filter is applied. A change of the filter therefore never moves a photo from one group to the other.

### 4. Check Your Installation

Let us make sure that everything works. The first command runs the automatic checks, and the second one prints the cost of the model.

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python src/complexity.py
```

The first command should report its tests as `passed` after a few minutes. It draws its own small pictures, so it does not need the dataset. With a graphics card, these checks also train on the card. The second command needs the dataset, and it should show a total of 48.07 million operations.

Your project is ready, so let us use it.

## 💻 Usage

The usual work has two commands. The training comes first, and the final test uses its best model.

```
   train.py  --------->  runs/numpr/best.pt  --------->  evaluate.py
   It trains and         The model with the              It runs the
   validates.            best mAP so far.                final test.
```

*Figure 11. From the training to the final test.*

### 👀 Check the Pictures First

A model can only learn from what it receives. Each time a training or a final test starts, the program therefore draws a few pictures of each group, so that you can check them with your own eyes.

```
   picture file
        |
   [ framing ]     The picture is fitted into a square. A training picture
        |          is also changed at random.
        +----------------------------->  <group>_framed.png     grey, 128 x 128
        |
   [ cleaning ]    The noise is removed, then a threshold keeps the ink.
        |          The result has 128 x 128 pixels and one layer: [1, 1, 128, 128].
        +----------------------------->  <group>_ready.png      ink and paper
        |
        v
   the network
```

*Figure 12. The pictures which are drawn at each start.*

Let us look closer at the cleaning. The picture is first made clearer, and only then turned into ink and paper. **Noise** is the grain which a camera adds to a picture.

```
   grey picture, 128 pixels       This is the side of the model, with no upscaling.
        |
        v
   [ CLAHE ]                      Each small area gets a stronger contrast.
        |
        v
   [ bilateral filter ]           The noise goes down, and the edges stay.
        |
        v
   [ unsharp masking ]            1.65 x picture - 0.65 x blurred copy: sharper edges.
        |
        v
   [ threshold ]                  Each pixel becomes ink (1) or paper (0).
        |
        v
   [ closing ]                    Small breaks in a stroke are filled.
```

**Contrast** is the difference between dark and light. The next drawing shows what the last step, the **closing**, does to a broken stroke.

```
   broken stroke           the ink grows             the ink shrinks back
    ###  ###      -->       ##########       -->        ########
                                                  the break stays filled
```

The values are in `data.preprocess.clahe`, `denoise` and `closing`. The number `closing` is the side of the square which fills the gaps, so 8 means 8 x 8 pixels. A side of 8 is large for a picture of 128 pixels: it also fills the holes of the characters and the gaps between them, so that many of them become black blocks. A side of 2 keeps their shapes, and 1 switches the closing off. You should still check the sheets, since CLAHE can make the noise of a plain background stronger. A model which was saved before these steps keeps its own cleaning, which is a 3 x 3 Gaussian blur and a threshold.

**Two more views** can be added with `data.preprocess.channels: [ink, contrast, edges]`. The **contrast** view compares each pixel with the mean and the spread of its area. The **edges** view shows where the grey changes quickly. The input then has three layers, and each view has its own sheet.

The next table shows why you may want them. It gives how much of the shape of a character each view keeps when the light changes. It was measured on the 180 validation pictures, and 100 % means that the shape did not change at all.

| Change of the light | ink | contrast | edges |
|---|:---:|:---:|:---:|
| The picture is much darker. | 73 % | 100 % | 100 % |
| The picture is very pale. | 43 % | 100 % | 99 % |
| A strong shadow covers one side. | 89 % | 100 % | 99 % |
| Dark and pale are swapped. | 85 % | 100 % | 100 % |

This table measures the views, not the model. A gain in the answers of the model has not been measured. It was also made before the cleaning steps above, so the numbers of the ink view may now differ.

The training draws the `training` group and the `validation` group in `runs/numpr/samples/`. The final test draws the `test` group in `runs/numpr/test/samples/`. The sheets of a group show the same pictures at the same places, so that you can compare them. The red boxes come from the labels.

Now open the sheets and ask yourself three questions.

- **Can you still read each character?** If you cannot, the model will find it very hard too.
- **Does each red box surround its character?** If it does not, the picture and its label no longer agree.
- **Do the training characters have the same shape as the others?** A model learns the shapes that it sees.

The setting `data.sample_pictures` chooses the number of pictures, and 0 switches these drawings off.

Now that the pictures look right, let us see where the training starts from.

### 🔁 Start from a Model Which Has Already Learned

A new training does not have to start from random numbers. The setting `train.checkpoint.start_from` names a saved model, and the program reshapes it for the new format.

```
   runs/numpr_partial_v1/best.pt      a model which learned at 256 x 256
                |
                |  The first window is rewritten for 128 x 128 pixels.
                |  The new names start silent.
                |  The neurons which never fire receive new numbers.
                v
   the starting model                 mAP@0.5 = 0.809 before any learning
                |
                |  train.py
                v
   runs/numpr/best.pt                 replaced only by a better epoch
```

*Figure 13. How a training starts from a saved model.*

The last step deserves a few words. A **neuron** is a small unit of the classifier. It "fires" when it gives a number above zero. In the former model, 51 of the 96 neurons never fired, so they cost operations, helped no answer and could not learn.

```
   before:   box --> [ old numbers ] --> always 0 -------------> names
   after:    box --> [ new numbers ] --> fires on half ---( 0 )--> names
                                         of the boxes       |
                                                  not listened to yet
```

*Figure 14. A silent neuron is given a new start.*

The answers do not change, because nothing listens to a new neuron at first. During the training, the model learns to use it.

Before the first epoch, the program measures this starting model, writes the result in the log and saves it as `best.pt`. To start from random numbers instead, write `start_from: null`. In that case, a larger learning rate, such as 0.004, is more suitable.

### 🏋️ Training

This command starts the training.

```bash
.venv/bin/python src/train.py --config configs/numpr.yaml
```

At the end of every epoch, the program does the following work.

```
   learn ---> validate ---> is it the best model so far?
     ^                           |                |
     |                       yes |                | no
     |                           v                |
     |                  save best.pt and          |
     |                  draw its results          |
     |                           |                |
     |                           v                v
     |                   save a checkpoint and the history
     |                                    |
     |                                    v
     +----------- next epoch <------ draw the curves
```

*Figure 15. The work of one epoch. The settings ask for 60 epochs.*

Before we look at the messages, let us see where all this work happens. The setting `train.device` says where the model computes. With `auto`, the program takes the graphics card when PyTorch sees one, and the processor when it sees none.

```
  PROCESSOR                                    GRAPHICS CARD
  reads and cleans the pictures
              |
              +------- one batch of pictures ------> the model answers
                                                     the errors are measured
  draws the curves and the boxes                     the model is corrected
              ^                                               |
              +------- the scores and the boxes <-------------+
```

The training tells you which one it uses, in a line which begins with `The model computes on`. The final test and the prediction follow the same setting. The pictures are still read and cleaned by the processor. Your model is small, so the card may spend part of its time waiting for them. If so, try a larger value of `train.loader.workers`.

All messages are written with Loguru. On the screen, each one starts with its level and the part of the code that writes it, such as `success [train]:`. Spaces follow the short levels, such as `info`, so that every `[` starts in the same column. The training also copies them to the file `train.log`, where each one starts with the date and the time.

On a terminal, the first word has a colour, so that a problem is easy to see. The text after it keeps its usual colour, and the files receive no colour at all.

```
   level       colour             meaning
   info        blue               Here is some news about the work.
   success     green              The model has beaten its best score.
   warning     yellow             Something deserves your attention.
   error       red                Something went wrong.
   critical    red background     The program stops.
```

```
   on the screen    info    [checkpoint]: The checkpoint of epoch 2 was saved successfully.
   in train.log     2026-12-22 18:30:05 info    [checkpoint]: The checkpoint of epoch 2 was saved successfully.
```

Before the first epoch, the program shows the table of the layers, which the Model Zoo section explains. While it works, the program shows one bar for the training and one for the validation. Each bar gives the share that is done, the time spent, the time left, the speed and the errors so far. A table follows at the end of the epoch. The example below comes from a tiny trial on drawn shapes, so your numbers will be different.

```
Epoch 2/3 train     100%|██████████| 56/56 [00:07<00:00, fps=31 loss=2.093 heat=0.766 size=0.535 off=0.538 cls=0.255]
Epoch 2/3 valid     100%|██████████| 19/19 [00:01<00:00, fps=123 loss=1.716 heat=0.521 size=0.463 off=0.600 cls=0.132]

success [train]: The mAP@0.5:0.95 is the best so far, so best.pt was saved.
info    [checkpoint]: The checkpoint of epoch 2 was saved successfully.
info    [train]: The results of the epoch follow.
Epoch 2 of 3 took 10 s. About 10 s remain. The learning rate is 2.02e-03.
errors              total     heat     size   offset    class
  training          2.093    0.766    0.535    0.538    0.255
  validation        1.716    0.521    0.463    0.600    0.132
measures              now   change     best
  mAP@0.5           0.868   +0.578    0.868   (epoch 2)
  mAP@0.5:0.95      0.256   +0.175    0.256   (epoch 2)
  precision         0.787   +0.551    0.787   (epoch 2)
  recall            0.873   +0.636    0.873   (epoch 2)
  F1                0.827   +0.591    0.827   (epoch 2)
speed             prepare    model   decode      fps
  training         9.0 ms  19.9 ms        -     34.5
  validation       4.1 ms   5.0 ms   2.2 ms     88.2
```

*Figure 16. What you see in the terminal. The **change** column compares with the epoch before.*

The names `heat`, `size`, `off` and `cls` are the four errors of the model: the centres, the sizes, the small corrections of position and the names. All four should become smaller as the training goes on.

Now that you can read the errors, let us look at the speed. It is given in **fps**, which means "frames per second": the number of pictures that are processed in one second. It covers the whole work on a picture, in three parts.

```
   one picture:   prepare         -->  model              -->  decode
                  read and clean       find the characters     keep the boxes and
                                       and name them           remove the doubles
                  <------------------- time of one picture ------------------->

   fps = number of pictures / time spent in these three parts
```

- **On the bar, the speed is live.** It is the speed of the latest group of pictures, so it changes while you watch.
- **In the table, the speed is the mean of the epoch.** The table also gives the time of one picture in each part.
- **The training has no decoding.** Its `model` time covers the whole learning step, and its `prepare` time includes the random changes of the pictures.
- **The three times are added one after another.** In real time, the training goes faster than its fps, because several helpers prepare pictures at the same moment.

On an Intel Core i5-1035G1 processor with 7 GB of memory, one epoch took about 90 seconds. The whole training therefore needs about 2 hours and 30 minutes. The results appear in the folder `runs/numpr/`.

```
   runs/numpr/
   |-- best.pt                The model with the best mAP. This is the one to use.
   |-- config.yaml            The settings of this training.
   |-- history.csv            One line per epoch, for a spreadsheet.
   |-- history.json           The same history, for a program.
   |-- train.log              The messages, each one with its date and time.
   |-- samples/               Some pictures as the model receives them, drawn at each start.
   |-- renders/
   |   |-- epoch_001/         The results of the first epoch, which is always the best so far.
   |   |   |-- pictures/      Validation pictures with their boxes, at their own size.
   |   |   |-- confusion.png  Which characters are mistaken for others.
   |   |   |-- pr_curve.png   How precision changes when recall grows.
   |   |   `-- class_ap.png   The quality for each character.
   |   `-- epoch_003/         One folder for each epoch which beat the best score.
   |-- plots/
   |   |-- losses.png         The errors, which should go down.
   |   |-- scores.png         The scores, which should go up.
   |   `-- learning_rate.png  The size of the learning steps.
   `-- checkpoints/
       |-- epoch_098.pt       One file per epoch.
       |-- epoch_099.pt       Only the three newest ones are kept.
       |-- epoch_100.pt
       `-- last.pt            The newest one, used to continue.
```

*Figure 17. What a training writes. The folder of checkpoints takes about 5 MB.*

A checkpoint is saved at every epoch. To save space, the program then deletes the oldest numbered files, which is called a **rotation**. The setting `train.checkpoint.keep` says how many stay, and `null` keeps them all. The files `last.pt` and `best.pt` are never deleted.

```
   train.checkpoint.keep: 3, at the end of epoch 7

   epoch_001.pt  ...  epoch_004.pt   |   epoch_005.pt   epoch_006.pt   epoch_007.pt
   <---------- deleted ---------->   |   <------------------ kept ------------------>
```

*Figure 18. The rotation of the checkpoints.*

The results are drawn only when the model beats its best score, so the newest folder of `renders/` shows the model saved in `best.pt`.

```
   epoch              1        2        3        4
   mAP@0.5:0.95     0.20     0.20     0.30     0.10
                     |        |        |        |
   new best?        yes    no, equal  yes    no, lower
                     |                 |
   renders/      epoch_001          epoch_003   <-- the same model as best.pt
```

*Figure 19. When the results are drawn. These scores are invented to show the rule.*

To watch the model learn, open the same file of the folder `pictures` in these folders one after the other. For example, `000.jpg` shows the same validation picture every time. Each file has the size of the original picture. Green boxes are the true ones, and red boxes are those that the model found, with their names. The setting `eval.epoch_pictures` chooses the number of pictures, and 0 switches all these drawings off.

If the training stops before the end, you can continue it. Open [configs/numpr.yaml](configs/numpr.yaml) and change one setting.

```yaml
train:
  checkpoint:
    resume: true   # true continues the saved training, if there is one.
```

Then run the same command as before. You may keep this value: when the folder holds no checkpoint, the program warns you and starts a new training. You can also continue once without editing the file, by adding `--set train.checkpoint.resume=true` to the command.

Here is what the program does when it starts.

```
   Is there a checkpoint in the output folder?

        yes                                  no
         |                                    |
         |-- resume: true    it continues     it starts a new training, after it has
         `-- resume: false   it stops         moved older results to previous_<date>/
```

So a training is never deleted. To start again while a checkpoint exists, choose another folder. You can change any setting with `--set`, as in this short trial of two epochs.

```bash
.venv/bin/python src/train.py --config configs/numpr.yaml --set train.epochs=2 --set output.folder=runs/trial
```

> [!IMPORTANT]
> When you continue a training that used `--set`, type the same `--set` options again, and make sure that `train.checkpoint.resume` is `true`.

> [!TIP]
> The folder `runs/` holds trained files and it is not listed in `.gitignore`. Add the line `runs/` to that file before you save your work with git.

### 🧪 Final Test

When the training is finished, this command tests the best model on the test pictures that the validation did not use. The file `best.pt` remembers the share, so a later change of the settings cannot mix the two groups.

```bash
.venv/bin/python src/evaluate.py --config configs/numpr.yaml
```

At the end, the screen shows two tables. They have the same form as those of an epoch. The numbers below are invented to show this form.

```text
measures             test      gap    valid
  mAP@0.5           0.841   -0.009    0.850   (epoch 82)
  mAP@0.5:0.95      0.509   -0.012    0.521   (epoch 82)
  precision         0.948   +0.002    0.946   (epoch 82)
  recall            0.911   +0.000    0.911   (epoch 82)
  F1                0.929   +0.001    0.928   (epoch 82)
speed             prepare    model   decode      fps
  test             3.5 ms   1.3 ms   0.8 ms    178.2
```

The column `test` gives this test. The column `valid` gives the scores of the **validation** of the best model, `best.pt`, with its epoch. The column `gap` shows the difference between the two.

```text
gap     =   test         -   valid
-0.009  =   0.841        -   0.850
   ^
   a minus sign: the test scores lower than the validation
```

The validation and the test use different pictures, so a small gap is normal.

The results are written in `runs/numpr/test/`.

| File | What it shows |
|---|---|
| `report.json` | All the numbers, the speed and the cost of the model. |
| `test.log` | The messages of the test, each one with its date and time. |
| `samples/` | Some test pictures as the model receives them. |
| `pr_curve.png` | How precision changes when recall grows. |
| `class_ap.png` | The quality for each character. |
| `confusion.png` | Which characters are mistaken for others. |
| `examples/` | A few pictures with the boxes that the model found. |

To test another saved model, add `--weights` and the path of its file.

> [!IMPORTANT]
> Never use the test results to choose your settings. If you do, the test can no longer tell how good the model is.

### ⚙️ Settings

All the settings are in [configs/numpr.yaml](configs/numpr.yaml). Each part of the program has its own section, and the parts of the training are inside `train`.

```
   data                          the folders of the pictures
     |-- preprocess              how each picture is cleaned
     |-- augment                 how the training pictures are changed
     `-- filter                  which pictures are left out
   model                         the network
     `-- classifier              its neurons and its dropout
   train                         the epochs, the seed and where to compute
     |-- loader                  the batches and the helpers
     |-- optimizer               how the model is corrected
     |-- scheduler               how the learning rate changes
     |-- ema                     the smooth copy of the model
     |-- loss                    how the errors are counted
     `-- checkpoint              saving, continuing and the best model
   eval, output                  the measures and the folder of the results
```

To change one of these values from the command line, join the names with dots, as in `--set train.optimizer.learning_rate=0.002`.

The classifier has its own section, `model.classifier`. Its **dropout** switches off some neurons at random during the training, so that the model cannot rely on only a few of them. It has no effect when the model is tested. To try a stronger value, add `--set model.classifier.dropout=0.3` to the training command.

Now that you know where to look, here are the settings that you will change most often.

| Setting | Value | What it does |
|---|---|---|
| `data.val_from_test` | 0.5 | It is the share of the test pictures used for validation. |
| `data.sample_pictures` | 8 | It sets how many pictures of each group are drawn at the start. |
| `data.filter.keep_empty` | `true` | When it is `false`, pictures with an empty label file are left out. |
| `data.preprocess.input_size` | 128 | It is the side of the square that the model receives. |
| `data.preprocess.detail` | 1 | The picture is cleaned at that side. A larger number would upscale it first. |
| `data.preprocess.window` | 15 | It is the side of the area around a pixel, in pixels of the model. |
| `data.preprocess.offset` | 0.02 | A pixel is ink when it is darker than its area by this amount. |
| `data.preprocess.clahe` | see the file | It strengthens the contrast of each small area. `null` switches it off. |
| `data.preprocess.denoise` | see the file | It lowers the noise and sharpens the edges. `null` gives the older 3 x 3 blur. |
| `data.preprocess.closing` | 8 | It is the side of the square which fills gaps in the ink. 1 switches it off. |
| `data.preprocess.channels` | `[ink]` | It lists the views given to the model, one layer each. |
| `model.stem_stride` | 1 | The first layer keeps every pixel with 1, and halves the picture with 2. |
| `model.classifier.hidden` | 96 | It is the number of neurons of the classifier. |
| `model.classifier.dropout` | 0.1 | It is the share of these neurons switched off at random while the model learns. |
| `model.max_detections` | 128 | It is the largest number of characters found in one picture. |
| `train.epochs` | 60 | It sets the number of epochs. |
| `train.device` | `auto` | It says where the model computes: `auto`, `cpu`, `cuda` or `rocm`. |
| `train.loader.batch_size` | 48 | It sets how many pictures are learned at the same time. |
| `train.optimizer.learning_rate` | 0.001 | It sets the size of the learning steps. |
| `train.optimizer.weight_decay` | 0.02 | It gently keeps the numbers of the model small. |
| `train.scheduler.warmup_epochs` | 3 | The learning rate rises during these first epochs. |
| `train.scheduler.warmup_start_learning_rate` | 0.0 | The learning rate just before the first batch. |
| `train.scheduler.min_learning_rate` | 0.00004 | The lowest learning rate, reached at the end of the training. |
| `train.ema.decay` | 0.998 | It sets how smooth the saved copy of the model is. |
| `train.checkpoint.resume` | `true` | The saved training is continued. Without a checkpoint, a new one starts. |
| `train.checkpoint.start_from` | `runs/numpr_partial_v1/best.pt` | It names the saved model from which a new training starts. |
| `train.checkpoint.keep` | 3 | It sets how many numbered checkpoints are kept. |
| `train.checkpoint.best_metric` | `map50_95` | It chooses the score that names the best model. |
| `train.threads` | 4 | It sets how many parts of the processor are used. |
| `eval.score_threshold` | 0.3 | Boxes with a lower score are not counted or drawn. |
| `eval.epoch_pictures` | 12 | It sets how many validation pictures are drawn for a new best model. |
| `output.folder` | `runs/numpr` | It says where the results are written. |

A lighter format is also possible. It reads pictures of 160 x 160 pixels, halves them in the first layer and needs only 26.5 million operations. Before any learning, its mAP@0.5 is 0.756. The next command trains it in its own folder.

```bash
.venv/bin/python src/train.py --config configs/numpr.yaml --set data.preprocess.input_size=160 --set model.stem_stride=2 --set data.preprocess.window=19 --set output.folder=runs/numpr_160
```

### 📝 Python API

An **API** is the set of functions that your own program can call. There is no ready-made command to read one picture, so use the two short pieces of code below. Put them in the same file, for example `read_one.py`, in the root folder, and run it with `.venv/bin/python read_one.py`.

#### 0. Load the model

```python
import sys

sys.path.insert(0, "src")  # The modules of the project are in this folder.

from pathlib import Path

from loguru import logger

from config import read_yaml
from predict import load_reader, read_characters

# The saved model also brings the cleaning with which it was trained.
settings = read_yaml(Path("configs/numpr.yaml"))
model, config = load_reader(settings, Path("runs/numpr/best.pt"))
```

#### 1. Read one picture

```python
# The picture is cleaned in the same way as during the training.
found = read_characters(model, "my_picture.jpg", config)

# The boxes are already given in pixels of your picture.
for box, score, name in zip(found["boxes"], found["scores"], found["names"]):
    left, top, right, bottom = box.round().astype(int).tolist()
    logger.info(f"{name} {score:.2f} {left} {top} {right} {bottom}")
```

The program writes one message for each character. It gives the name, the score and then the left, top, right and bottom edges of the box, in pixels. A message ends with a text such as the following one.

```
B 0.74 270 261 359 369
```

Only the characters of which the model is sure are written, and they are sorted from left to right.

Now that you can use the model, here is where each part of the code lives.

## 🧭 Map of the Project

```
  digic/
  |-- configs/numpr.yaml     All the settings of the experiment.
  |-- configs/characters.yaml   The 62 names that the model can give.
  |-- src/
  |   |-- train.py           Start here. It trains the model.
  |   |-- evaluate.py        It runs the final test.
  |   |-- complexity.py      It counts the operations.
  |   |-- architecture.py    It shows every layer of the network.
  |   |
  |   |-- config.py          It reads the settings.
  |   |-- hardware.py        It chooses the processor or the graphics card.
  |   |-- dataset.py         It serves the pictures and the labels.
  |   |-- filtering.py       It leaves out bad pictures and writes the caches.
  |   |-- labels.py          It reads the label files and checks them.
  |   |-- augment.py         It slants, zooms and dirties the training pictures. It turns none.
  |   |-- preprocess.py      It cleans each picture.
  |   |-- samples.py         It draws the pictures as the model receives them.
  |   |-- model.py           It describes the network.
  |   |-- losses.py          It measures the errors during the training.
  |   |-- engine.py          It runs one epoch of training or of validation.
  |   |-- decode.py          It turns the outputs into named boxes.
  |   |-- metrics.py         It computes precision, recall and mAP.
  |   |-- checkpoint.py      It saves and reloads the training.
  |   |-- transfer.py        It starts a new training from a saved model.
  |   |-- history.py         It writes the history files.
  |   |-- progress.py        It shows the progress bars and the tables.
  |   |-- speed.py           It counts the pictures processed each second.
  |   |-- console.py         It sets the pattern of the messages and of the log files.
  |   `-- plots.py           It draws the curves, the results and the examples.
  |-- tests/                 The automatic checks.
  |-- docs/                  The request, the specification and the sources.
  |-- AGENTS.md              The rules for writing text.
  `-- commands.md            The rules for writing code.
```

*Figure 20. The main files and their jobs.*

> [!NOTE]
> The request of the project is in [docs/context.md](docs/context.md), and [docs/specs.md](docs/specs.md) was written before the code. The code differs from that plan in three ways. It has a fourth stage for large characters, it reads each point from four neighbouring cells, and it removes boxes that cover each other. It has 62 outputs as planned, but only 36 of them can be learned from NumPR.

The next section tells how good the model is today.

## 📊 Evaluation

First, let us understand the scores with a small example. Imagine a picture with **10** characters. The model draws **8** boxes, and **7** of them are right.

```
   Precision = right boxes / drawn boxes       = 7 / 8   = 0.875
               "Can I trust what it shows?"

   Recall    = right boxes / real characters   = 7 / 10  = 0.700
               "Did it miss anything?"
```

*Figure 21. Precision and recall look at two different kinds of mistake.*

- The **F1** score joins precision and recall into one number.
- The **mAP** is the average quality over all the classes, for all possible score limits.
- A box is right when its name is right and it overlaps the true box enough. **mAP@0.5** asks for an overlap of one half. **mAP@0.5:0.95** is the average over stricter and stricter demands, so it is always harder.

All these scores go from 0 to 1, and higher is better.

**Table 1: Validation on the test folder, on 180 pictures.** The new model has not learned anything new yet: it uses the numbers of the former one.

| Model | Size of the picture | Operations | Precision↑ | Recall↑ | mAP@0.5↑ | mAP@0.5:0.95↑ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| The former model (`numpr_partial_v1`) | 256 | 48.13 million | 0.960 | 0.863 | 0.794 | 0.477 |
| **digic**, starting model | 128 | 48.07 million | 0.963 | 0.870 | **0.809** | **0.481** |

The settings of the cleaning were chosen with these pictures, so the figures may be a little too good. The final test will tell.

The graph below shows how the former model learned. It was validated on 494 pictures of the training folder, so its figures cannot be compared with Table 1.

<div align="center">

<img src="docs/assets/validation_scores.png" width="900" alt="Two graphs in which the validation scores rise quickly and then more slowly until epoch 47."/>

*Figure 22. The scores were still rising slowly when this training stopped.*

</div>

> [!CAUTION]
> These are **not** test results. No final test on the NumPR test pictures has been run yet, and those pictures look different, with smaller and tilted characters.

Quality is one side of the story, and speed is the other.

## ⚡ Inference Speed

**Inference** means using a trained model. These times were measured on an Intel Core i5-1035G1 processor, using one thread, on a drawn picture of 640 x 480 pixels. Each number is the middle value of 100 runs.

| Step | The former model, 256 x 256 | digic, 128 x 128 |
|---|:---:|:---:|
| Reading and cleaning the picture | 3.7 ms | 3.7 ms |
| Finding the centres | 3.8 ms | 4.7 ms |
| Sizing and naming each box, then removing extra boxes | 1.6 ms | 1.7 ms |
| **Total** | **9.5 ms** | **10.3 ms** |

digic reads about 97 pictures per second. It is **a little slower** than the former model. With the two other views, the total rises to 11.8 ms.

The time to start Python and to load the model is not counted. Four threads were not faster than one, and a very large photo takes longer to read.

Do not compare this figure with the fps of the training and of the validation. Those are measured on your computer while it works, with groups of 32 pictures and several threads, so they are not the speed for one picture on the final machine.

Fast as it is, the model has limits that you should know.

## ⚠️ Known Limits

- **Handwriting is not tested.** The model learned only from number plates.
- **One picture gives at most 128 characters.**
- **The small letters are not learned.** The model has 62 outputs, but NumPR has no small letter, so 26 outputs stay silent.
- **Two letters are not measured.** The test pictures have no box for `I` or `Q`.
- **The validation and the final test are small.** Each has 180 pictures, so their scores move more easily.
- **The test score may be a little too good.** Some test pictures were looked at when the changes to the training pictures were chosen.
- **A phone photo may be read on its side**, because the code ignores the rotation note stored in the file.
- **The model does not join characters into words.** Your program must put them in reading order.

The last sections give practical information about the project.

## 🤝 Community & Contact

The project has no public discussion group or contact address yet. Please speak to the person who gave you the code.

## 📚 Citation

No paper has been written about this project, so there is nothing to cite yet.

## 🙏 Acknowledgements

digic uses ideas from the following works. The full list, with references, is in [docs/sources.md](docs/sources.md).

1. **Objects as Points** (CenterNet) finds an object by its centre.
2. **CornerNet** and **Focal Loss** show how to learn those centres.
3. **MobileNets** gives convolutions that need few operations.
4. **Feature Pyramid Networks** mixes views of several sizes.

The code also relies on PyTorch, torchvision, NumPy, Pillow, Matplotlib, PyYAML, Loguru, tqdm, torchinfo and pytest. The layout of this page follows the README of IndexTTS.

## 📄 Licence

A **licence** is the text that says what other people may do with a work.

- **The code** has no licence file yet. Until one is chosen, other people should not assume that they may copy or share it.
- **The dataset** NumPR has no licence that we could find. Confirm its origin and its terms before any commercial use. Its pictures show number plates, so rules about personal data may also apply.
- **The libraries** used by the code have licences that allow commercial use.
