// Section 4 : normalisation, couleur et multi-echelle
// Places libres (0) ou occupees (1), LBP + plus proche voisin.
// Usage : LBP.exe [dossier_des_images]     (par defaut : C:/CNRPark)

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

const int N = 500;  // images par classe, pour training et pour test (250 si trop lent)

typedef std::vector<float> Descripteur;

// Ajoute a "sortie" les 256 compteurs LBP d'une image a un canal.
void ajouterLBP(const cv::Mat& canal, bool normaliser, Descripteur& sortie)
{
    const int dl[8] = { -1, -1, -1,  0,  1,  1,  1,  0 };
    const int dc[8] = { -1,  0,  1,  1,  1,  0, -1, -1 };
    float h[256] = { 0 };

    for (int l = 1; l < canal.rows - 1; ++l)
        for (int c = 1; c < canal.cols - 1; ++c)
        {
            const uchar centre = canal.at<uchar>(l, c);
            int code = 0;
            for (int k = 0; k < 8; ++k)
                code = (code << 1) | (canal.at<uchar>(l + dl[k], c + dc[k]) > centre ? 1 : 0);
            h[code] += 1.f;
        }

    // Normalisation : des frequences (somme = 1) au lieu de nombres de pixels.
    if (normaliser)
    {
        const float total = static_cast<float>((canal.rows - 2) * (canal.cols - 2));
        for (float& v : h) v /= total;
    }
    sortie.insert(sortie.end(), h, h + 256);
}

// Pyramide : image entiere en 3x3 blocs, reduite aux 2/3 en 2x2, au 1/3 en 1 bloc.
// Soit 9 + 4 + 1 = 14 histogrammes mis bout a bout.
void ajouterPyramide(const cv::Mat& canal, bool normaliser, Descripteur& sortie)
{
    for (int niveau = 3; niveau >= 1; --niveau)
    {
        cv::Mat reduite;
        cv::resize(canal, reduite, cv::Size(canal.cols * niveau / 3, canal.rows * niveau / 3),
                   0, 0, cv::INTER_AREA);

        for (int i = 0; i < niveau; ++i)
            for (int j = 0; j < niveau; ++j)
            {
                const int haut = reduite.rows * i / niveau, bas = reduite.rows * (i + 1) / niveau;
                const int gauche = reduite.cols * j / niveau, droite = reduite.cols * (j + 1) / niveau;
                ajouterLBP(reduite(cv::Range(haut, bas), cv::Range(gauche, droite)), normaliser, sortie);
            }
    }
}

enum Couleur { GRIS, RVB_CONCATENE, RVB_SOMME, NB_COULEURS };
const char* NOMS[NB_COULEURS] = { "Gris", "RVB bout a bout", "RVB additionnes" };

Descripteur decrire(const cv::Mat& image, Couleur couleur, bool pyramide, bool normaliser)
{
    std::vector<cv::Mat> canaux;
    if (couleur == GRIS)
    {
        cv::Mat gris;
        cv::cvtColor(image, gris, cv::COLOR_BGR2GRAY);
        canaux.push_back(gris);
    }
    else
        cv::split(image, canaux);

    Descripteur resultat;
    for (const auto& canal : canaux)
    {
        Descripteur d;
        if (pyramide) ajouterPyramide(canal, normaliser, d);
        else          ajouterLBP(canal, normaliser, d);

        if (couleur == RVB_SOMME && !resultat.empty())
            for (size_t i = 0; i < d.size(); ++i) resultat[i] += d[i];  // meme taille qu'en gris
        else
            resultat.insert(resultat.end(), d.begin(), d.end());
    }
    return resultat;
}

// Images rangees dans un sous-dossier "free" ou "busy", dans un ordre melange.
std::vector<std::string> listerImages(const std::string& racine, const std::string& classe)
{
    std::vector<cv::String> tous;
    cv::glob(racine + "/*.jpg", tous, true);

    std::vector<std::string> images;
    for (const auto& f : tous)
    {
        std::string chemin = f;
        std::replace(chemin.begin(), chemin.end(), '\\', '/');
        if (chemin.find("/" + classe + "/") != std::string::npos)
            images.push_back(chemin);
    }
    std::sort(images.begin(), images.end());
    std::mt19937 generateur(42);  // graine fixe : memes images qu'a la section 3
    std::shuffle(images.begin(), images.end(), generateur);
    return images;
}

struct Image
{
    cv::Mat pixels;
    int label;  // 0 = libre, 1 = occupe
};

bool charger(std::vector<Image>& jeu, const std::vector<std::string>& fichiers, int debut, int label)
{
    for (int i = debut; i < debut + N; ++i)
    {
        const cv::Mat pixels = cv::imread(fichiers[i], cv::IMREAD_COLOR);
        if (pixels.empty())
        {
            std::cerr << "Image illisible : " << fichiers[i] << '\n';
            return false;
        }
        jeu.push_back({ pixels, label });
    }
    return true;
}

void evaluer(const std::vector<Image>& training, const std::vector<Image>& test,
             Couleur couleur, bool pyramide, bool normaliser, std::ofstream& csv)
{
    std::vector<Descripteur> base, requetes;
    for (const auto& e : training) base.push_back(decrire(e.pixels, couleur, pyramide, normaliser));
    for (const auto& t : test) requetes.push_back(decrire(t.pixels, couleur, pyramide, normaliser));

    int confusion[2][2] = { { 0, 0 }, { 0, 0 } };  // [reel][predit]
    const auto debut = std::chrono::steady_clock::now();

    for (size_t t = 0; t < requetes.size(); ++t)
    {
        double meilleur = 0;
        int predit = -1;
        for (size_t e = 0; e < base.size(); ++e)
        {
            double sad = 0;
            for (size_t i = 0; i < base[e].size(); ++i) sad += std::abs(requetes[t][i] - base[e][i]);
            if (predit < 0 || sad < meilleur)
            {
                meilleur = sad;
                predit = training[e].label;
            }
        }
        ++confusion[test[t].label][predit];
    }

    const double secondes =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - debut).count();
    const int vn = confusion[0][0], fp = confusion[0][1];
    const int fn = confusion[1][0], vp = confusion[1][1];
    const double taux = 100.0 * (vp + vn) / test.size();
    const double precision = vp + fp > 0 ? 100.0 * vp / (vp + fp) : 0;
    const double rappel = vp + fn > 0 ? 100.0 * vp / (vp + fn) : 0;
    const char* echelle = pyramide ? "multi" : "simple";
    const char* norm = normaliser ? "oui" : "non";
    const int taille = static_cast<int>(base[0].size());

    std::printf("%-16s %-7s %-4s %6d  %6.2f %%  %6.2f %%  %6.2f %%  %4d %4d %4d %4d  %7.2f s\n",
                NOMS[couleur], echelle, norm, taille, taux, precision, rappel, vn, fp, fn, vp, secondes);
    std::fflush(stdout);
    csv << NOMS[couleur] << ';' << echelle << ';' << norm << ';' << taille << ';' << taux << ';'
        << precision << ';' << rappel << ';' << vn << ';' << fp << ';' << fn << ';' << vp << ';'
        << secondes << '\n';
}

int main(int argc, char** argv)
{
    const std::string racine = argc > 1 ? argv[1] : "C:/CNRPark";
    const std::vector<std::string> libres = listerImages(racine, "free");
    const std::vector<std::string> occupees = listerImages(racine, "busy");
    if (libres.size() < 2 * N || occupees.size() < 2 * N)
    {
        std::cerr << "Il faut au moins " << 2 * N << " images par classe dans " << racine << '\n';
        return 1;
    }

    std::vector<Image> training, test;
    if (!charger(training, libres, 0, 0) || !charger(training, occupees, 0, 1) ||
        !charger(test, libres, N, 0) || !charger(test, occupees, N, 1))
        return 1;
    std::cout << "Training : " << training.size() << " images, test : " << test.size() << " images\n\n";

    std::ofstream csv("resultats_section4.csv");
    csv << "Couleur;Echelle;Normalise;Taille;Reconnaissance;Precision;Rappel;VN;FP;FN;VP;Temps_s\n";
    std::printf("Couleur          Echelle Norm Taille    Taux    Precision  Rappel     VN   FP   FN   VP    Temps\n");

    for (int pyramide = 0; pyramide < 2; ++pyramide)
        for (int couleur = 0; couleur < NB_COULEURS; ++couleur)
            for (int normaliser = 0; normaliser < 2; ++normaliser)
                evaluer(training, test, static_cast<Couleur>(couleur), pyramide == 1, normaliser == 1, csv);
    return 0;
}
