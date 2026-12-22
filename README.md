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
| **Validation** | It is a check during the training, on pictures that the model does not learn from. |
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
  - It draws the curves of the training and runs a final test.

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
  `-- test/                  Pictures for the final test (360 files).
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
```

> [!NOTE]
> `train_data` and `test_data` each take exactly one folder. Both folders must number the classes in the same way.

There is no validation folder, so the code keeps one tenth of the training pictures for validation.

```
   train folder (4965 pictures)                      test folder (360 pictures)
   +---------------------------------------+----+    +--------------------------+
   |  Training: 4466 pictures              | V  |    |  Used once, at the end.  |
   +---------------------------------------+----+    +--------------------------+
                                             ^
                                             Validation: 494 pictures.
```

*Figure 7. The three roles of the pictures. The five damaged pictures of the dataset are skipped.*

### 4. Check Your Installation

Let us make sure that everything works. The first command runs the automatic checks, and the second one prints the cost of the model.

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python src/complexity.py
```

The first command should end with `164 passed` after one or two minutes. It draws its own small pictures, so it does not need the dataset. The second command needs the dataset, and it should show a total of 48.13 million operations.

Your project is ready, so let us use it.

## 💻 Usage

The usual work has two commands. The training comes first, and the final test uses its best model.

```
   train.py  --------->  runs/numpr/best.pt  --------->  evaluate.py
   It trains and         The model with the              It runs the
   validates.            best mAP so far.                final test.
```

*Figure 8. From the training to the final test.*

### 🏋️ Training

This command starts the training.

```bash
.venv/bin/python src/train.py --config configs/numpr.yaml
```

At the end of every epoch, the program does the following work.

```
   learn  -->  validate  -->  keep the model   -->  save a       -->  write the  -->  draw the
                              if it is the best     checkpoint        history         curves
     ^                                                                                  |
     |                                                                                  |
     +------------------------------ next epoch ----------------------------------------+
```

*Figure 9. The work of one epoch. The settings ask for 100 epochs.*

All messages are written with Loguru, so each one starts with the date and the time. Before the first epoch, the program shows the table of the layers, which the Model Zoo section explains. While it works, the program shows one bar for the training and one for the validation. Each bar gives the share that is done, the time spent, the time left and the errors so far. A table follows at the end of the epoch. The example below comes from a tiny trial on drawn shapes, so your numbers will be different.

```
Epoch 2/3 train     100%|██████████| 56/56 [00:03<00:00, loss=1.775 heat=0.558 size=0.499 off=0.495 cls=0.222]
Epoch 2/3 valid     100%|██████████| 19/19 [00:00<00:00, loss=1.516 heat=0.448 size=0.423 off=0.495 cls=0.150]

Epoch 2 of 3 took 4 s. About 4 s remain. The learning rate is 5.05e-03.
errors              total     heat     size   offset    class
  training          1.775    0.558    0.499    0.495    0.222
  validation        1.516    0.448    0.423    0.495    0.150
measures              now   change     best
  mAP@0.5           0.844   +0.627    0.844   (epoch 2)
  mAP@0.5:0.95      0.299   +0.259    0.299   (epoch 2)
  precision         0.874   +0.590    0.874   (epoch 2)
  recall            0.787   +0.287    0.787   (epoch 2)
  F1                0.828   +0.466    0.828   (epoch 2)
The mAP@0.5:0.95 is the best so far, so best.pt was saved.
```

*Figure 10. What you see in the terminal. The **change** column compares with the epoch before.*

The names `heat`, `size`, `off` and `cls` are the four errors of the model: the centres, the sizes, the small corrections of position and the names. All four should become smaller as the training goes on.

On an Intel Core i5-1035G1 processor with 7 GB of memory, one epoch took about 81 seconds. The whole training therefore needs about 2 hours and 15 minutes. The results appear in the folder `runs/numpr/`.

```
   runs/numpr/
   |-- best.pt                The model with the best mAP. This is the one to use.
   |-- config.yaml            The settings of this training.
   |-- history.csv            One line per epoch, for a spreadsheet.
   |-- history.json           The same history, for a program.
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

*Figure 11. What a training writes. The folder of checkpoints takes about 5 MB.*

A checkpoint is saved at every epoch. To save space, the program then deletes the oldest numbered files, which is called a **rotation**. The setting `train.keep_checkpoints` says how many stay, and `null` keeps them all. The files `last.pt` and `best.pt` are never deleted.

```
   keep_checkpoints: 3, at the end of epoch 7

   epoch_001.pt  ...  epoch_004.pt   |   epoch_005.pt   epoch_006.pt   epoch_007.pt
   <---------- deleted ---------->   |   <------------------ kept ------------------>
```

*Figure 12. The rotation of the checkpoints.*

If the training stops before the end, you can continue it. Open [configs/numpr.yaml](configs/numpr.yaml) and change one setting.

```yaml
train:
  resume: true   # false starts a new training, true continues the saved one.
```

Then run the same command as before. Set the value back to `false` before you start a new training. You can also continue once without editing the file, by adding `--set train.resume=true` to the command.

A new training never writes over an older one. To start again, choose another folder. You can change any setting with `--set`, as in this short trial of two epochs.

```bash
.venv/bin/python src/train.py --config configs/numpr.yaml --set train.epochs=2 --set output.folder=runs/trial
```

> [!IMPORTANT]
> When you continue a training that used `--set`, type the same `--set` options again, and make sure that `train.resume` is `true`.

> [!TIP]
> The folder `runs/` holds trained files and it is not listed in `.gitignore`. Add the line `runs/` to that file before you save your work with git.

### 🧪 Final Test

When the training is finished, this command tests the best model.

```bash
.venv/bin/python src/evaluate.py --config configs/numpr.yaml
```

The results are written in `runs/numpr/test/`.

| File | What it shows |
|---|---|
| `report.json` | All the numbers, and the cost of the model. |
| `pr_curve.png` | How precision changes when recall grows. |
| `class_ap.png` | The quality for each character. |
| `confusion.png` | Which characters are mistaken for others. |
| `examples/` | A few pictures with the boxes that the model found. |

To test another saved model, add `--weights` and the path of its file.

> [!IMPORTANT]
> Never use the test results to choose your settings. If you do, the test can no longer tell how good the model is.

### ⚙️ Settings

All the settings are in [configs/numpr.yaml](configs/numpr.yaml). These are the ones that you will change most often.

| Setting | Value | What it does |
|---|---|---|
| `train.epochs` | 100 | It sets the number of epochs. |
| `train.resume` | `false` | When it is `true`, the training saved in the output folder is continued. |
| `train.batch_size` | 32 | It sets how many pictures are learned at the same time. |
| `train.learning_rate` | 0.004 | It sets the size of the learning steps. |
| `train.threads` | 4 | It sets how many parts of the processor are used. |
| `train.best_metric` | `map50_95` | It chooses the score that names the best model. |
| `preprocess.threshold` | `true` | It keeps only ink and paper. |
| `eval.score_threshold` | 0.3 | Boxes with a lower score are not counted or drawn. |
| `train.keep_checkpoints` | 3 | It sets how many numbered checkpoints are kept. |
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
size = config["preprocess"]["input_size"]

# The picture is cleaned in the same way as during the training.
ink = prepare_picture(read_grey(picture, size), config["preprocess"])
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
  |   |-- dataset.py         It reads the pictures and the labels.
  |   |-- augment.py         It turns, stretches and dirties the training pictures.
  |   |-- preprocess.py      It cleans each picture.
  |   |-- model.py           It describes the network.
  |   |-- losses.py          It measures the errors during the training.
  |   |-- engine.py          It runs one epoch of training or of validation.
  |   |-- decode.py          It turns the outputs into named boxes.
  |   |-- metrics.py         It computes precision, recall and mAP.
  |   |-- checkpoint.py      It saves and reloads the training.
  |   |-- history.py         It writes the history files.
  |   |-- progress.py        It shows the progress bars and the tables.
  |   |-- console.py         It sends warnings and errors to Loguru.
  |   `-- plots.py           It draws the curves and the examples.
  |-- tests/                 The automatic checks.
  |-- docs/                  The request, the specification and the sources.
  |-- AGENTS.md              The rules for writing text.
  `-- commands.md            The rules for writing code.
```

*Figure 13. The main files and their jobs.*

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

*Figure 14. Precision and recall look at two different kinds of mistake.*

- The **F1** score joins precision and recall into one number.
- The **mAP** is the average quality over all the classes, for all possible score limits.
- A box is right when its name is right and it overlaps the true box enough. **mAP@0.5** asks for an overlap of one half. **mAP@0.5:0.95** is the average over stricter and stricter demands, so it is always harder.

All these scores go from 0 to 1, and higher is better.

**Table 1: Validation after 47 of 100 epochs**, on 494 pictures that the model did not learn from.

| Model | Precision↑ | Recall↑ | F1↑ | mAP@0.5↑ | mAP@0.5:0.95↑ |
|---|:---:|:---:|:---:|:---:|:---:|
| **digic** (58,033 parameters) | 0.959 | 0.889 | 0.923 | 0.836 | 0.503 |

<div align="center">

<img src="docs/assets/validation_scores.png" width="900" alt="Two graphs in which the validation scores rise quickly and then more slowly until epoch 47."/>

*Figure 15. The scores were still rising slowly when this training stopped.*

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

Fast as it is, the model has limits that you should know.

## ⚠️ Known Limits

- **Handwriting is not tested.** The model learned only from number plates.
- **There are no small letters.** The dataset has only digits and capital letters.
- **Two letters are not measured.** The test pictures have no box for `I` or `Q`.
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
