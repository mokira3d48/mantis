# Spécifications d'un modèle qui trouve et reconnaît des caractères

Ce document répond à la demande décrite dans [context.md](context.md). Il présente un modèle petit et rapide, qui est consacré aux chiffres et aux lettres. Le modèle n'est pas encore construit, et tous les nombres de ce document sont donc des prévisions ou des objectifs.

Commençons par voir ce que le modèle doit faire.

## 1. Le rôle du modèle

Le modèle reçoit une image. Pour chaque **caractère** (une lettre ou un chiffre), il indique **où** se trouve ce caractère et **lequel** c'est.

```
        L'image entre.                         La réponse sort.

   +-----------------------+             +-----------------------+
   |                       |             |  +---+   +---+        |
   |    A       7          |             |  | A |   | 7 |        |
   |                       |   MODÈLE    |  +---+   +---+        |
   |           k           |  ========>  |          +---+        |
   |                       |             |          | k |        |
   |                       |             |          +---+        |
   +-----------------------+             +-----------------------+
                                            ^
                                            La boîte dit OÙ.
                                            Le nom dans la boîte dit LEQUEL.
```

*Figure 1. Le modèle dessine une boîte autour de chaque caractère et lui donne un nom.*

Le modèle connaît 62 noms, qui sont les chiffres de 0 à 9, les majuscules de A à Z et les minuscules de a à z.

Il doit aussi rester léger. Une **opération** est une addition ou une multiplication. Le modèle utilise au maximum 5 millions d'opérations pour une image de 256 × 256 **pixels**, c'est-à-dire les petits carrés qui forment l'image.

Maintenant que le but est clair, voyons comment préparer l'image.

## 2. Le nettoyage de l'image

Seule la forme de l'écriture nous intéresse. Cinq étapes retirent donc tout ce qui est inutile.

```
  Photo en couleurs
       |
       v
  [1] Niveaux de gris ..... Les couleurs disparaissent et seuls les gris restent.
       |
       v
  [2] Redimensionnement ... L'image tient dans un carré de 128 pixels de côté.
       |
       v
  [3] Nettoyage du gris ... Le contraste monte et les contours deviennent nets.
       |
       v
  [4] Seuillage ........... Chaque pixel devient de l'encre (1) ou du papier (0).
       |
       v
  [5] Fermeture ........... Les petites coupures des traits sont bouchées.
       |
       v
  Image propre en noir et blanc
```

*Figure 2. Cinq étapes transforment une photo en un dessin propre de l'écriture.*

La troisième étape se fait elle-même en quatre temps. Le **contraste** est la différence entre le sombre et le clair. Le **bruit** est le grain qu'un appareil photo ajoute à l'image. Le dessin suivant montre comment on améliore le gris sans abîmer les contours :

```
   image grise
        |
        v
   CLAHE ................... chaque petite zone reçoit plus de contraste.
        |
        v
   filtre bilatéral ........ I' : chaque pixel est mélangé avec ses voisins
        |                         proches ET de gris semblable.
        v
   flou gaussien de I' ..... I_flou : une copie floue (sigma = 1,1).
        |
        v
   masque flou ............. I_net = 1,65 x I' - 0,65 x I_flou
                             Les contours deviennent plus francs.
```

La quatrième étape demande de l'attention. Un **seuil** est une limite, et les pixels plus sombres que cette limite comptent comme de l'encre. Nous utilisons un seuil différent pour chaque petite zone, appelé **seuil adaptatif**, à cause des ombres.

```
   La vraie page              Un seuil pour toute         Un seuil par zone
                              la page
   lumière    ombre
  +--------+--------+        +--------+--------+        +--------+--------+
  |   A    |   B    |        |   A    |########|        |   A    |   B    |
  +--------+--------+        +--------+--------+        +--------+--------+
                              Le B est perdu.            Les deux lettres restent.
```

*Figure 3. Un seuil local protège l'écriture qui se trouve dans l'ombre.*

Nous devrons aussi tester le modèle sans la quatrième étape, car le seuillage peut effacer les traits pâles ou très fins.

Après le seuillage, il reste parfois de petites coupures dans les traits. La cinquième étape, appelée **fermeture**, les bouche : l'encre grossit d'abord, puis elle revient à sa taille.

```
   trait coupé            l'encre grossit          l'encre revient
    ###  ###      -->       ##########      -->       ########
                                                  la coupure reste bouchée
```

*Figure 4. La fermeture répare un trait coupé.*

La fermeture utilise un carré de 8 pixels de côté, que l'on peut changer avec le réglage `data.preprocess.closing`. Ce carré est grand pour une image de 128 pixels : il bouche aussi l'intérieur des caractères et les espaces qui les séparent, et beaucoup deviennent des blocs noirs. Un carré de 2 pixels garde leurs formes, et la valeur 1 supprime la fermeture.

Une fois l'image propre, elle peut entrer dans le réseau de neurones.

## 3. Le réseau de neurones

Un **réseau de neurones** est un programme qui apprend à partir d'exemples. Il utilise des **convolutions**, qui sont de petites fenêtres qui glissent sur l'image pour y chercher des motifs. Une **carte** est la grille qui indique où un motif apparaît.

Le réseau est formé de quatre parties. Le **backbone** cherche les motifs, le **neck** les rassemble, la **tête des boîtes** répond à la question « où ? » et le **classifieur** répond à la question « lequel ? ».

```
  Image propre, 256 x 256
       |
       v
  BACKBONE (il trouve des traits, puis des courbes, puis des formes)
    1re couche   128 x 128     8 cartes
    étage 1        64 x 64    16 cartes    2 blocs  ---+  détails fins
    étage 2        32 x 32    32 cartes    4 blocs  ---+  détails moyens
    étage 3        16 x 16    64 cartes    3 blocs  ---+  vue large
                                                       |
                                                       v
  NECK (il mélange les trois vues)            64 x 64, 24 cartes
                                                       |
                   +-----------------------------------+
                   |                                   |
                   v                                   v
            TÊTE DES BOÎTES  ------ boîtes ----->  CLASSIFIEUR
            Elle dit « où ».                       Il dit « lequel ».
```

*Figure 5. L'image passe par le backbone, puis par le neck, et arrive chez deux spécialistes.*

Regardons maintenant de quoi est fait un bloc.

### 3.1. Le backbone

La première couche est une convolution ordinaire, avec une fenêtre de 3 × 3 pixels. Ensuite viennent les **blocs**. Chaque bloc fait en deux étapes économiques le travail d'une grande convolution. On parle de convolution **séparable en profondeur**.

```
  cartes reçues
       |
       v
  Étape A : chaque carte est parcourue par sa propre fenêtre de 3 x 3.
       |
       v
  Étape B : une fenêtre de 1 x 1 mélange les cartes entre elles.
       |
       v
  cartes produites
```

*Figure 6. Un bloc regarde d'abord les formes, puis il mélange les informations.*

Le premier bloc de chaque étage divise par deux la largeur et la hauteur des cartes.

Les trois étages donnent trois vues différentes, et le neck doit maintenant les réunir.

### 3.2. Le neck

Chaque vue passe par une convolution de 1 × 1, qui la ramène à 24 cartes. Les petites cartes sont ensuite agrandies en recopiant leurs cases.

```
  étage 3 (16 x 16) --> convolution 1x1 --> agrandissement ---+
                                                              |
  étage 2 (32 x 32) --> convolution 1x1 --> agrandissement ---+--> addition
                                                              |       |
  étage 1 (64 x 64) --> convolution 1x1 ----------------------+       v
                                                                   1 bloc
                                                                      |
                                                                      v
                                                             64 x 64, 24 cartes
```

*Figure 7. Le neck additionne les trois vues dans une seule grande carte.*

Avec cette carte, le modèle peut enfin chercher les caractères.

### 3.3. La tête des boîtes

La tête des boîtes contient une convolution de 3 × 3, où chaque carte a sa propre fenêtre, puis une convolution de 1 × 1.

```
                                        +--> 1 carte de chaleur (le centre)
  carte du neck --> 3x3 --> 1x1 --------+--> 2 cartes (la largeur et la hauteur)
                                        +--> 2 cartes (une petite correction)
```

*Figure 8. La tête des boîtes produit cinq cartes à partir de la carte du neck.*

La **carte de chaleur** brille au centre de chaque caractère. Nous gardons chaque point qui brille plus que ses huit voisins.

Une fois les boîtes trouvées, il reste à nommer les caractères.

### 3.4. Le classifieur

Le classifieur regarde neuf points dans chaque boîte, sur la carte du neck.

```
     Une boîte trouvée
     +----------------------+
     |   o      o      o    |        Chaque « o » est un point qui donne 24 nombres.
     |                      |        Les neuf points donnent donc 216 nombres.
     |   o      o      o    |  --->  Une couche les réduit à 96 nombres.
     |                      |        Une dernière couche donne 62 notes.
     |   o      o      o    |        La meilleure note donne le nom.
     +----------------------+
```

*Figure 9. Le classifieur travaille seulement là où un caractère a été trouvé, ce qui économise beaucoup d'opérations.*

Avec cette conception, vérifions que la limite est respectée.

## 4. Le coût du modèle

Le graphique suivant compte les opérations de chaque partie, pour une image qui contient 128 caractères.

```
  Nettoyage de l'image     ###                        0,28 millions
  Backbone                 #######################   2,27 millions
  Neck                     ############              1,20 millions
  Tête des boîtes          ###                        0,28 millions
  Classifieur              #######                    0,68 millions
                                                     -------------
  Total                                              4,71 millions  (limite : 5)
```

*Figure 10. La conception reste sous la limite de 5 millions d'opérations sur torchinfo.*

La ligne du nettoyage date d'avant les étapes décrites dans la section 2. Avec elles, le compteur du projet donne environ 2,4 millions d'opérations pour nettoyer une image. Le tableau de torchinfo ne les montre pas, car il ne compte que le réseau, qui demande 4,93 millions d'opérations.

Ces nombres viennent d'un calcul sur la conception, qui ne compte pas les comparaisons. Le réseau possède environ 48 000 **paramètres**, qui sont les nombres qu'il apprend.

La conception est prête sur le papier, et il faut maintenant instruire le modèle avec des exemples.

## 5. L'entraînement

Un ordinateur fabrique la plupart des leçons, et de vraies photos servent à contrôler le résultat.

```
  Polices d'imprimerie ------+
                             |     On colle des caractères          Des milliers
  Écriture à la main --------+-->  sur de nombreux fonds,   ----->  d'images avec
  (collection EMNIST)        |     avec du flou, des ombres         des boîtes
  Textures de papier --------+     et des inclinaisons.             exactes.

  Photos réelles, annotées à la main ----------------------------> l'examen final
```

*Figure 11. Les images fabriquées servent à apprendre, et les photos réelles servent à l'examen.*

EMNIST est une collection gratuite de caractères écrits à la main.

Pendant l'entraînement, une **perte** mesure les erreurs du modèle. La « perte focale » sert à trouver les centres, car elle insiste sur les points difficiles. La « perte L1 » sert à apprendre les tailles, car elle mesure l'écart avec la vraie valeur. L'« entropie croisée » sert à apprendre les noms, car elle punit le modèle quand il donne une faible note au bon nom.

Trois méthodes modernes vont aussi nous aider.

- Un grand modèle **professeur** guide notre petit modèle pendant qu'il apprend.
- Le modèle s'entraîne avec des chemins supplémentaires, que nous réunissons ensuite en un seul, sans coût au moment de l'utilisation.
- Les nombres du modèle sont rangés sur 8 bits, ce qui le rend plus léger et souvent plus rapide.

Pour terminer, il faut décider ce que signifie réussir.

## 6. Les objectifs et les limites

Une boîte trouvée doit d'abord bien recouvrir la vraie boîte.

```
     vraie boîte
    +----------+
    |          |
    |     +----+-----+
    |     |####|     |     La zone « #### » est la partie commune.
    |     |####|     |     La boîte est correcte si cette partie vaut au moins
    +-----+----+     |     la moitié de la surface couverte par les deux boîtes.
          |          |
          +----------+
          boîte trouvée
```

*Figure 12. Une boîte est correcte quand elle recouvre assez la vraie boîte.*

Le tableau suivant donne nos **objectifs**, qui ne sont pas encore des résultats.

| Type d'écriture | Caractères retrouvés et bien nommés | Boîtes proposées qui sont justes |
|---|---|---|
| L'écriture est imprimée. | Nous visons au moins 95 %. | Nous visons au moins 95 %. |
| L'écriture est manuscrite. | Nous visons au moins 85 %. | Nous visons au moins 85 %. |

La première version lit des caractères séparés, qui mesurent au moins 10 pixels de haut et qui sont inclinés de 15 degrés au maximum. L'écriture liée sera beaucoup plus difficile. Certaines formes, comme « o » et « O », demandent de comparer leur taille avec celle des voisines. Le petit classifieur est la partie la moins sûre, et nous devons donc le tester en premier.

Le [Makefile](../Makefile) demande aussi de l'attention. Il parle d'un autre projet, appelé Mantis, et il télécharge un backbone nommé MobileNetV4-Conv-S. D'après les chiffres publiés, qu'il reste à vérifier, ce backbone dépasse à lui seul plusieurs fois notre limite. La conception décrite ici ne l'utilise donc pas.

Avant de commencer le code, quelques points restent à décider.

## 7. Les points à confirmer

- La limite compte-t-elle les additions et les multiplications séparément, comme le suppose ce document ?
- Le modèle doit-il aussi lire les accents, comme « é », et la ponctuation ?
- Quelle machine fera fonctionner le modèle ?
