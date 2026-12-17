# Section 4 : normalisation, couleur et multi-échelle

## Consigne

Optimiser la classification des places de parking (libre ou occupée) par la
normalisation, le passage en couleur et le passage au multi-échelle.

## Méthode

Même protocole qu'en section 3 : 500 images par classe pour le training et 500
autres pour le test (mêmes images, graine 42), plus proche voisin, distance SAD.

- **Normalisation :** chaque histogramme est divisé par son nombre de pixels
  codés, sa somme vaut alors 1.
- **Couleur :** un LBP par canal R, V, B. Le schéma du cours indique un vecteur
  de 256 sans préciser la combinaison : les deux variantes sont testées
  (histogrammes mis bout à bout, ou additionnés).
- **Multi-échelle :** pyramide à 3 niveaux, comme sur le schéma du cours.

![Pyramide à trois niveaux](images/pyramide.png)

## Résultats

![Simple contre multi-échelle](images/comparaison.png)

| Couleur | Échelle | Normalisé | Taille | Reconnaissance | Précision | Rappel | Temps |
|---|---|---|---|---|---|---|---|
| Gris | simple | non | 256 | 97,2 % | 96,8 % | 97,6 % | 0,11 s |
| Gris | simple | oui | 256 | 97,1 % | 96,8 % | 97,4 % | 0,12 s |
| RVB bout à bout | simple | non | 768 | 97,4 % | 97,2 % | 97,6 % | 0,36 s |
| RVB bout à bout | simple | oui | 768 | 97,4 % | 97,2 % | 97,6 % | 0,35 s |
| RVB additionnés | simple | non | 256 | 97,1 % | 96,8 % | 97,4 % | 0,31 s |
| RVB additionnés | simple | oui | 256 | 97,1 % | 96,8 % | 97,4 % | 0,30 s |
| Gris | multi | non | 3584 | 99,0 % | 99,2 % | 98,8 % | 3,69 s |
| Gris | multi | oui | 3584 | 99,0 % | 99,2 % | 98,8 % | 3,84 s |
| RVB bout à bout | multi | non | 10752 | 98,8 % | 99,4 % | 98,2 % | 8,07 s |
| RVB bout à bout | multi | oui | 10752 | 98,8 % | 99,4 % | 98,2 % | 6,45 s |
| RVB additionnés | multi | non | 3584 | 98,8 % | 99,4 % | 98,2 % | 2,67 s |
| RVB additionnés | multi | oui | 3584 | 98,8 % | 99,4 % | 98,2 % | 3,92 s |

Mesures en Release x64, Core Ultra 7 256V, 16 Go de RAM. Les temps concernent
uniquement les comparaisons (un million par ligne) et varient d'une exécution à
l'autre.

Sortie du programme :

![Sortie console](images/capture_console.png)

## Analyse

- **Le multi-échelle apporte le gain principal** : en gris, les erreurs passent
  de 28 à 10 sur 1000. Les blocs conservent une information sur la position des
  motifs.
- **La normalisation a très peu d'effet** (une image au plus) : toutes les images
  ont la même taille. L'écart observé vient sans doute d'une égalité départagée
  différemment par les arrondis.
- **La couleur n'apporte pas de gain net** : +0,2 point en simple échelle avec les
  canaux bout à bout, -0,2 point en multi-échelle.
- Les écarts de quelques images sur un seul tirage sont à interpréter avec
  prudence. Training et test viennent des mêmes caméras, les scores sont donc
  probablement optimistes.

## Lancer

```text
LBP.exe [dossier_des_images]    (par défaut : C:/CNRPark)
```

Le programme écrit le tableau dans `resultats_section4.csv` (fourni ici sous le
nom `resultats.csv`).

## Environnement

- Windows 11, Visual Studio Community 2026 (C++), OpenCV 4.14.0
- Intel Core Ultra 7 256V, 16 Go de RAM

## Compiler un programme

1. Créer un projet « Application console » C++ et remplacer son code par le
   `main.cpp` de la section voulue.
2. Dans les propriétés du projet (plateforme x64), en supposant OpenCV extrait dans `C:\opencv` :

| Réglage | Valeur |
|---|---|
| C/C++ → Général → Autres répertoires Include | `C:\opencv\build\include` |
| Éditeur de liens → Général → Répertoires de bibliothèques | `C:\opencv\build\x64\vc16\lib` |
| Éditeur de liens → Entrée → Dépendances (Debug) | `opencv_world4140d.lib` |
| Éditeur de liens → Entrée → Dépendances (Release) | `opencv_world4140.lib` |
| Débogage → Environnement | `PATH=C:\opencv\build\x64\vc16\bin;%PATH%` |

3. Lancer avec `Ctrl+F5`.

## Données

Le jeu complet n'est pas inclus : télécharger
[CNRPark-Patches-150x150](http://cnrpark.it/dataset/CNRPark-Patches-150x150.zip)
et l'extraire dans `C:\CNRPark`.

## Autres sections

- [Section 1](https://github.com/seydi-alioune-gueye/lbp-section1-descripteur)
- [Section 2](https://github.com/seydi-alioune-gueye/lbp-section2-classification)
- [Section 3](https://github.com/seydi-alioune-gueye/lbp-section3-metriques)
- [Section 5](https://github.com/seydi-alioune-gueye/lbp-section5-augmentation)
- [Section 6](https://github.com/seydi-alioune-gueye/lbp-section6-multivues)
- [Deep learning (Keras)](https://github.com/seydi-alioune-gueye/lbp-section8-deeplearning)
