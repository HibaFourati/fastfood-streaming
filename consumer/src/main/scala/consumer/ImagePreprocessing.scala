package consumer

import java.awt.image.BufferedImage
import java.io.{ByteArrayInputStream, File}
import javax.imageio.ImageIO
import scala.io.Source

object ImagePreprocessing {

  // Toutes les images sont ramenées à 32 × 32 pixels.
  val ImageSize = 32

  // Ouvre une image à partir de son chemin, puis prépare ses pixels.
  // Cette méthode sert notamment aux tests sur un fichier précis.
  def prepareImage(path: String): Array[Float] = {
    preparePixels(ImageIO.read(new File(path)))
  }

  // Ouvre une image à partir des octets déjà lus par Spark.
  // Les Consumer utilisent cette méthode pour préparer les images.
  def prepareImage(content: Array[Byte]): Array[Float] = {

    // Permet à ImageIO de lire les octets comme un flux.
    val stream = new ByteArrayInputStream(content)

    try {
      preparePixels(ImageIO.read(stream))
    } finally {
      stream.close()
    }
  }

  // Les deux méthodes précédentes utilisent cette même préparation.
  private def preparePixels(image: BufferedImage): Array[Float] = {

    // ImageIO renvoie null s'il ne trouve pas de lecteur pour ce format.
    require(image != null, "Image illisible ou format non reconnu.")

    // Réserve une place pour chaque composante RGB :
    // 32 × 32 pixels × 3 couleurs = 3 072 valeurs.
    val features = new Array[Float](ImageSize * ImageSize * 3)

    // Parcourt la grille finale ligne par ligne, puis pixel par pixel.
    // Les coordonnées vont de 0 à 31.
    for {
      y <- 0 until ImageSize
      x <- 0 until ImageSize
    } {

      // Pour chaque pixel de la grille finale, choisit le pixel
      // correspondant dans l'image d'origine, sans mélanger les couleurs.
      // C'est le redimensionnement au plus proche voisin (NEAREST).
      // math.min empêche de dépasser les limites de l'image d'origine.
      val sourceX = math.min(
        ((x + 0.5) * image.getWidth / ImageSize).toInt,
        image.getWidth - 1
      )

      val sourceY = math.min(
        ((y + 0.5) * image.getHeight / ImageSize).toInt,
        image.getHeight - 1
      )

      // Récupère la couleur du pixel sélectionné.
      // getRGB regroupe les composantes de couleur dans un entier.
      val rgb = image.getRGB(sourceX, sourceY)

      // Extrait séparément le rouge, le vert et le bleu.
      // Chaque composante est comprise entre 0 et 255.
      val red = (rgb >> 16) & 255
      val green = (rgb >> 8) & 255
      val blue = rgb & 255

      // Calcule la position du pixel dans le tableau à une dimension.
      // Chaque pixel occupe trois places consécutives : rouge, vert, bleu.
      val index = (y * ImageSize + x) * 3

      // Convertit les valeurs en décimaux et les ramène entre 0 et 1.
      // Conserve l'ordre RGB pour chaque pixel.
      features(index) = red.toFloat / 255.0f
      features(index + 1) = green.toFloat / 255.0f
      features(index + 2) = blue.toFloat / 255.0f
    }

    // Renvoie les 3 072 valeurs utilisées pour l'apprentissage
    // ou pour la prédiction, selon le programme appelant.
    features
  }

  // Test indépendant : compare la préparation Scala aux valeurs
  // produites en Python pour la même image.
  def main(args: Array[String]): Unit = {

    val actual = prepareImage(
      "data/Source/Valid/Burger/Burger-Valid (1).jpeg"
    )

    // Lit les valeurs de référence exportées par Python.
    val source = Source.fromFile("models/check_input.csv")

    val expected = try {
      // Transforme les nombres séparés par des virgules en tableau de Float.
      source.mkString.trim.split(",").map(_.toFloat)
    } finally {
      source.close()
    }

    // Vérifie que les deux préparations donnent le même nombre de valeurs.
    require(actual.length == expected.length)

    // Associe chaque valeur Scala à la valeur Python correspondante,
    // puis cherche le plus grand écart absolu.
    val maxDifference = actual.zip(expected)
      .map { case (a, b) => math.abs(a - b) }
      .max

    println(s"Nombre de valeurs : ${actual.length}")
    println(s"Écart maximal avec Python : $maxDifference")

    // Accepte uniquement un écart inférieur ou égal à un millionième.
    require(
      maxDifference <= 0.000001f,
      "La préparation Scala diffère de celle de Python."
    )

    println("Préparation de l'image Python / Scala : OK")
  }
}