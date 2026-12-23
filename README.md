<div align="center">

# digic

**A Small and Fast Model That Finds and Reads Characters in a Picture**

English | [Spécifications en français](docs/specs.md)

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![48.13 million operations](https://img.shields.io/badge/operations-48.13_M-2ea44f)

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
| **digic** with the NumPR settings | 36 (`0` to `9` and `A` to `Z`) | 58,033 | 48.13 million | about 290 KB |

The next drawing shows the path of one picture through the model, and the cost of each step.

```
  Your picture (any size)
         |
         v
  +-------------+   It makes the picture smaller, turns it grey, softens it
  |  Cleaning   |   and keeps only ink (1) and paper (0).         2.82 million
  +-------------+   The result is a square of 256 x 256 pixels.
         |
         v
  +-------------+   Four stages look for strokes, then curves,
  |  Backbone   |   then whole shapes.                           23.86 million
  +-------------+
         |
         v
  +-------------+   It mixes what the four stages saw into
  |    Neck     |   24 maps of 64 x 64 cells.                    12.19 million
  +-------------+
         |
         +------------------------------+
         |                              |
         v                              v
  +-------------+                +--------------+
  |  Box head   |  boxes         |  Classifier  |  It reads 9 points
  |  WHERE?     | -------------> |  WHICH ONE?  |  inside each box.
  +-------------+                +--------------+
    2.75 million                    6.19 million
         |                              |
         +--------------+---------------+
                        |
                        v
          Boxes with names. Boxes that cover each other are removed.

  Other small sums: 0.32 million.          TOTAL: 48.13 million
```

*Figure 2. The five parts of the model. One "million" means one million additions and multiplications.*

The classifier is counted for 128 characters, which is the most that the model can return. You can check all these numbers with the command `python src/complexity.py`.

Figure 2 shows the five parts, but each part is made of many layers. To see every one of them, run the following command. The training also prints this table when it starts.

```bash
.venv/bin/python src/architecture.py --config configs/numpr.yaml
```

The table is made by the [torchinfo](https://github.com/TylerYep/torchinfo) library, and it has one line for each layer. The next drawing explains how to read a line.

```
  Layer (type (var_name))   Input Shape        Output Shape       Param #    Kernel Shape
  └─Conv2d (0)              [1, 1, 256, 256]   [1, 8, 128, 128]   72         [3, 3]
       |                           |                  |            |            |
  the kind of layer           what goes in       what comes out   learned     the size of
  (a convolution)             1 picture,         1 picture,       numbers     the window
                              1 grey map,        8 maps,          (parameters)
                              256 x 256          128 x 128
```

*Figure 3. How to read one line of the table of the layers.*

The lines are shifted to the right to show which layer is inside which part. In the lines of the classifier, `[128, 216]` means 128 boxes with 216 numbers for each box.

The table shows layers only. Two steps are not layers, so they have no line: the neck adds its views together, and the classifier reads 9 points in each box. At the bottom, the table gives 58,033 parameters and 22.67 million "mult-adds". Do not compare this last number with the limit of 50 million. It counts a multiplication and its addition as one operation, and it leaves out the cleaning. The command `complexity.py` gives the full count.

With the model in mind, let us see what is new.

## 📣 News

- `2026/12/22` 🔥 We release the first version of the code.
  - It trains the model and checks it at the end of every epoch.
  - It saves a checkpoint at every epoch, deletes the old ones and keeps the best model.
  - It draws the curves at every epoch and the results of each new best model, and it runs a final test.

The next section shows the model at work.

## 🎬 Demos

<div align="center">

<img src="docs/assets/demo.png" width="480" alt="Seven red boxes with names on two lines of black characters. Three characters of the first line have no box of their own."/>

*Figure 4. A real answer of the model on a picture drawn by the computer.*

</div>

Each yellow label gives a name and a **score**, which tells how sure the model is, from 0 to 1. The model found all four characters of the second line. On the first line it found only `A`, `B` and `2`, and the box of the `2` is too wide.

This model learned for only 47 epochs, and only from number plates. It had never seen this kind of clean page, so your own model may answer differently.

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
- You do not need a graphics card. The code runs on the processor only.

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

> [!IMPORTANT]
> The `Makefile` comes from another project named Mantis. Only `make install` and `make unit_tests` are useful here. Do **not** use `make backbone_weights`, because those weights were learned on ImageNet, whose pictures are limited to non-commercial research.

### 3. Get the Dataset

There is no model to download, but you need pictures to learn from. This project was built with **NumPR**, a set of pictures of number plates. The pictures are **not** part of the project, so ask the person who gave you the code for them.

The folder of the dataset must look like this.

```
  NumPR/
  |-- data.yaml              The list of the 36 names.
  |-- train/                 Pictures to learn from (4965 files).
  |   |-- images/            plate_01.jpg, plate_02.jpg, ...
  |   `-- labels/            plate_01.txt, plate_02.txt, ...
  `-- test/                  Pictures to check and test the model (360 files).
      |-- images/
      `-- labels/
```

*Figure 5. Each picture has a text file with the same name.*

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

*Figure 6. How to read one line of a label file.*

Then open [configs/numpr.yaml](configs/numpr.yaml) and write the places of your files. A path may start with `~`, which means your home folder.

```yaml
data:
  classes_file: ~/Datasets/NumPR/data.yaml
  train_data: "~/Datasets/NumPR/train"
  test_data: "~/Datasets/NumPR/test"
  val_from_test: 0.5
```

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

*Figure 7. The three roles of the pictures. The numbers count the pictures which pass the filter below.*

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

*Figure 8. The questions that the filter asks about each picture.*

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

The first command should end with `182 passed` after one or two minutes. It draws its own small pictures, so it does not need the dataset. The second command needs the dataset, and it should show a total of 48.13 million operations.

Your project is ready, so let us use it.

## 💻 Usage

The usual work has two commands. The training comes first, and the final test uses its best model.

```
   train.py  --------->  runs/numpr/best.pt  --------->  evaluate.py
   It trains and         The model with the              It runs the
   validates.            best mAP so far.                final test.
```

*Figure 9. From the training to the final test.*

### 👀 Check the Pictures First

A model can only learn from what it receives. Each time a training or a final test starts, the program therefore draws a few pictures of each group, so that you can check them with your own eyes. It draws them at two moments.

```
   picture file
        |
   [ framing ]     The picture is resized to "input_size" pixels.
        |          A training picture is also changed at random.
        +----------------------------->  <group>_framed.png    grey pictures
        |
   [ cleaning ]    A Gaussian filter, then the threshold.
        |
        +----------------------------->  <group>_ready.png     ink and paper only
        |
        v
   the network
```

*Figure 10. The two moments at which the pictures are drawn.*

The training draws the `training` group and the `validation` group in `runs/numpr/samples/`. The final test draws the `test` group in `runs/numpr/test/samples/`. The two sheets of a group show the same pictures at the same places, so that you can compare them. The red boxes come from the labels.

Now open the `ready` sheet and ask yourself three questions.

- **Can you still read each character?** If you cannot, the model will find it very hard too.
- **Does each red box surround its character?** If it does not, the picture and its label no longer agree.
- **Do the training characters have the same shape as the others?** A model learns the shapes that it sees.

If a character is clear in the `framed` sheet but has vanished in the `ready` sheet, the cleaning is the cause. The threshold compares each pixel with the small area around it. The side of this area is `data.preprocess.window`, so it should be changed when `input_size` changes. The setting `data.sample_pictures` chooses the number of pictures, and 0 switches these drawings off.

Now that the pictures look right, let us train the model.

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

*Figure 11. The work of one epoch. The settings ask for 100 epochs.*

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

*Figure 12. What you see in the terminal. The **change** column compares with the epoch before.*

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
   |   |   |-- pictures.jpg   Validation pictures with their boxes.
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

*Figure 13. What a training writes. The folder of checkpoints takes about 5 MB.*

A checkpoint is saved at every epoch. To save space, the program then deletes the oldest numbered files, which is called a **rotation**. The setting `train.checkpoint.keep` says how many stay, and `null` keeps them all. The files `last.pt` and `best.pt` are never deleted.

```
   train.checkpoint.keep: 3, at the end of epoch 7

   epoch_001.pt  ...  epoch_004.pt   |   epoch_005.pt   epoch_006.pt   epoch_007.pt
   <---------- deleted ---------->   |   <------------------ kept ------------------>
```

*Figure 14. The rotation of the checkpoints.*

The results are drawn only when the model beats its best score, so the newest folder of `renders/` shows the model saved in `best.pt`.

```
   epoch              1        2        3        4
   mAP@0.5:0.95     0.20     0.20     0.30     0.10
                     |        |        |        |
   new best?        yes    no, equal  yes    no, lower
                     |                 |
   renders/      epoch_001          epoch_003   <-- the same model as best.pt
```

*Figure 15. When the results are drawn. These scores are invented to show the rule.*

To watch the model learn, open the file `pictures.jpg` of these folders one after the other. It shows the same validation pictures every time. Green dashed boxes are the true ones, and red boxes are those that the model found. The line above each picture counts both. The setting `eval.epoch_pictures` chooses the number of pictures, and 0 switches all these drawings off. Each drawing adds about 2 seconds and 0.4 MB.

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
   train                         the epochs, the seed and the processor
     |-- loader                  the batches and the helpers
     |-- optimizer               how the model is corrected
     |-- scheduler               how the learning rate changes
     |-- ema                     the smooth copy of the model
     |-- loss                    how the errors are counted
     `-- checkpoint              saving, continuing and the best model
   eval, output                  the measures and the folder of the results
```

To change one of these values from the command line, join the names with dots, as in `--set train.optimizer.learning_rate=0.002`.

Now that you know where to look, here are the settings that you will change most often.

| Setting | Value | What it does |
|---|---|---|
| `data.val_from_test` | 0.5 | It is the share of the test pictures used for validation. |
| `data.sample_pictures` | 8 | It sets how many pictures of each group are drawn at the start. |
| `data.filter.keep_empty` | `true` | When it is `false`, pictures with an empty label file are left out. |
| `train.epochs` | 100 | It sets the number of epochs. |
| `train.loader.batch_size` | 32 | It sets how many pictures are learned at the same time. |
| `train.optimizer.learning_rate` | 0.001 | It sets the size of the learning steps. |
| `train.optimizer.weight_decay` | 0.0005 | It gently keeps the numbers of the model small. |
| `train.scheduler.warmup_epochs` | 3 | The learning rate rises during these first epochs. |
| `train.ema.decay` | 0.998 | It sets how smooth the saved copy of the model is. |
| `train.checkpoint.resume` | `false` | When it is `true`, the saved training is continued. Without a checkpoint, a new one starts. |
| `train.checkpoint.keep` | 3 | It sets how many numbered checkpoints are kept. |
| `train.checkpoint.best_metric` | `map50_95` | It chooses the score that names the best model. |
| `train.threads` | 4 | It sets how many parts of the processor are used. |
| `data.preprocess.threshold` | `true` | It keeps only ink and paper. |
| `eval.score_threshold` | 0.3 | Boxes with a lower score are not counted or drawn. |
| `eval.epoch_pictures` | 12 | It sets how many validation pictures are drawn for a new best model. |
| `output.folder` | `runs/numpr` | It says where the results are written. |

### 📝 Python API

An **API** is the set of functions that your own program can call. There is no ready-made command to read one picture, so use the two short pieces of code below. Put them in the same file, for example `read_one.py`, in the root folder, and run it with `.venv/bin/python read_one.py`.

#### 0. Load the model

```python
import sys

sys.path.insert(0, "src")  # The modules of the project are in this folder.

import torch
from loguru import logger
from PIL import Image

from checkpoint import load_file
from decode import detect
from model import build_model, fuse_model
from preprocess import prepare_picture, read_grey

# The saved file holds the learned numbers and the settings of the training.
state = load_file("runs/numpr/best.pt")
config = state["config"]
model = build_model(config)
model.load_state_dict(state["model"])
model = fuse_model(model)  # This step makes the model faster.
```

#### 1. Read one picture

```python
picture = "my_picture.jpg"
size = config["data"]["preprocess"]["input_size"]

# The picture is cleaned in the same way as during the training.
ink = prepare_picture(read_grey(picture, size), config["data"]["preprocess"])
ink = torch.from_numpy(ink)[None, None]
with torch.no_grad():
    outputs = model(ink)
found = detect(model, outputs, config)[0]

# The boxes are given inside the small square, so we bring them back to the picture.
scale = size / max(Image.open(picture).size)
for box, score, label in zip(found["boxes"], found["scores"], found["labels"]):
    if score >= config["eval"]["score_threshold"]:
        left, top, right, bottom = (box / scale).round().astype(int).tolist()
        name = config["data"]["class_names"][label]
        logger.info(f"{name} {score:.2f} {left} {top} {right} {bottom}")
```

The program writes one message for each character. It gives the name, the score and then the left, top, right and bottom edges of the box, in pixels. For the picture of Figure 4, the first message ends with the following text.

```
B 0.74 270 261 359 369
```

The lines are sorted from the highest score to the lowest one, not from left to right.

Now that you can use the model, here is where each part of the code lives.

## 🧭 Map of the Project

```
  digic/
  |-- configs/numpr.yaml     All the settings of the experiment.
  |-- src/
  |   |-- train.py           Start here. It trains the model.
  |   |-- evaluate.py        It runs the final test.
  |   |-- complexity.py      It counts the operations.
  |   |-- architecture.py    It shows every layer of the network.
  |   |
  |   |-- config.py          It reads the settings.
  |   |-- dataset.py         It serves the pictures and the labels.
  |   |-- filtering.py       It leaves out bad pictures and writes the caches.
  |   |-- labels.py          It reads the label files and checks them.
  |   |-- augment.py         It turns, stretches and dirties the training pictures.
  |   |-- preprocess.py      It cleans each picture.
  |   |-- samples.py         It draws the pictures as the model receives them.
  |   |-- model.py           It describes the network.
  |   |-- losses.py          It measures the errors during the training.
  |   |-- engine.py          It runs one epoch of training or of validation.
  |   |-- decode.py          It turns the outputs into named boxes.
  |   |-- metrics.py         It computes precision, recall and mAP.
  |   |-- checkpoint.py      It saves and reloads the training.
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

*Figure 16. The main files and their jobs.*

> [!NOTE]
> The request of the project is in [docs/context.md](docs/context.md), and [docs/specs.md](docs/specs.md) was written before the code. The code differs from that plan in four ways. It has a fourth stage for large characters, it knows 36 classes instead of 62, it reads each point from four neighbouring cells, and it removes boxes that cover each other.

The next section tells how good the model is today.

## 📊 Evaluation

First, let us understand the scores with a small example. Imagine a picture with **10** characters. The model draws **8** boxes, and **7** of them are right.

```
   Precision = right boxes / drawn boxes       = 7 / 8   = 0.875
               "Can I trust what it shows?"

   Recall    = right boxes / real characters   = 7 / 10  = 0.700
               "Did it miss anything?"
```

*Figure 17. Precision and recall look at two different kinds of mistake.*

- The **F1** score joins precision and recall into one number.
- The **mAP** is the average quality over all the classes, for all possible score limits.
- A box is right when its name is right and it overlaps the true box enough. **mAP@0.5** asks for an overlap of one half. **mAP@0.5:0.95** is the average over stricter and stricter demands, so it is always harder.

All these scores go from 0 to 1, and higher is better.

**Table 1: Validation after 47 of 100 epochs**, on 494 pictures that the model did not learn from. These scores were measured before a change: the validation then used pictures of the training folder, so you cannot compare new scores with them.

| Model | Precision↑ | Recall↑ | F1↑ | mAP@0.5↑ | mAP@0.5:0.95↑ |
|---|:---:|:---:|:---:|:---:|:---:|
| **digic** (58,033 parameters) | 0.959 | 0.889 | 0.923 | 0.836 | 0.503 |

<div align="center">

<img src="docs/assets/validation_scores.png" width="900" alt="Two graphs in which the validation scores rise quickly and then more slowly until epoch 47."/>

*Figure 18. The scores were still rising slowly when this training stopped.*

</div>

> [!CAUTION]
> These are **not** test results. No final test on the NumPR test pictures has been run yet, and those pictures look different, with smaller and tilted characters.

Quality is one side of the story, and speed is the other.

## ⚡ Inference Speed

**Inference** means using a trained model. These times were measured on an Intel Core i5-1035G1 processor, using one thread, on a drawn picture of 640 x 480 pixels. Each number is the middle value of 100 runs.

| Step | Time (milliseconds) |
|---|:---:|
| Reading and cleaning the picture | 4.7 |
| Finding the centres and the sizes | 4.0 |
| Naming each box and removing extra boxes | 1.6 |
| **Total** | **10.5** |

This is about 95 pictures per second. The total was measured as a whole, so it differs a little from the sum of the three steps. The time to start Python and to load the model is not counted. Four threads gave the same total as one, and a very large photo takes longer to read.

Do not compare this figure with the fps of the training and of the validation. Those are measured on your computer while it works, with groups of 32 pictures and several threads, so they are not the speed for one picture on the final machine.

Fast as it is, the model has limits that you should know.

## ⚠️ Known Limits

- **Handwriting is not tested.** The model learned only from number plates.
- **There are no small letters.** The dataset has only digits and capital letters.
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
