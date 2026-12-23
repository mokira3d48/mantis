
Nous allons developper dans ce depos un modele de localisation
et de reconnaissance de caracteres dans une image. Le modele reconnait
et localise chaque caractere retrouver sur une image. Ce modele doit fonctionner
**moin de 5 M d'additions et multiplication au maximum sur le summary
de torchinfo**
afin de pouvoir l'intégrer
dans des machine de à faible coût de computation. Il ne s'agit pas de construire
un modele de detection d'objet en general. Il s'agit de construire un modele
de detection de caractères en particulier. Le fonctionnement de ce modele
sera basé sur les reseau de neurones qu'on va entrainer a reconnaitre
des formes de chiffres et de lettre en manuscrite comme en caractère
d'imprimerie. 

Etant donné qu'il s'agit de caractères, ce sont les forme de ces caractères
qui vont nous interesser. Donc, on fera des pretraitements sur l'image
afin d'extraire uniquement la forme des ecritures comme le grascale,
filtrage gaussian, seuillage avant de passer dans les couches de convolutions
du backbone et ainsi de suite jusqu'à la localisation et la classification
de chacun des chiffres et lettres detectés.
