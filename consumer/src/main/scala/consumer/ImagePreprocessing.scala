package consumer

import java.awt.image.BufferedImage
import java.io.{ByteArrayInputStream, File}
import javax.imageio.ImageIO
import scala.io.Source

object ImagePreprocessing {

  val ImageSize = 32

  // Lecture depuis un chemin : utile pour nos tests.
  def prepareImage(path: String): Array[Float] = {
    preparePixels(ImageIO.read(new File(path)))
  }

  // Lecture depuis le contenu fourni par Spark.
  def prepareImage(content: Array[Byte]): Array[Float] = {

    val stream = new ByteArrayInputStream(content)

    try {
      preparePixels(ImageIO.read(stream))
    } finally {
      stream.close()
    }
  }

  // Préparation commune aux deux façons de lire l'image.
  private def preparePixels(image: BufferedImage): Array[Float] = {

    require(image != null, "Image illisible ou format non reconnu.")

    val features = new Array[Float](ImageSize * ImageSize * 3)

    for {
      y <- 0 until ImageSize
      x <- 0 until ImageSize
    } {

      // Même redimensionnement NEAREST que dans Python.
      val sourceX = math.min(
        ((x + 0.5) * image.getWidth / ImageSize).toInt,
        image.getWidth - 1
      )

      val sourceY = math.min(
        ((y + 0.5) * image.getHeight / ImageSize).toInt,
        image.getHeight - 1
      )

      val rgb = image.getRGB(sourceX, sourceY)

      val red = (rgb >> 16) & 255
      val green = (rgb >> 8) & 255
      val blue = rgb & 255

      val index = (y * ImageSize + x) * 3

      features(index) = red.toFloat / 255.0f
      features(index + 1) = green.toFloat / 255.0f
      features(index + 2) = blue.toFloat / 255.0f
    }

    features
  }

  // Conserve notre test de comparaison avec Python.
  def main(args: Array[String]): Unit = {

    val actual = prepareImage(
      "data/Source/Valid/Burger/Burger-Valid (1).jpeg"
    )

    val source = Source.fromFile("models/check_input.csv")

    val expected = try {
      source.mkString.trim.split(",").map(_.toFloat)
    } finally {
      source.close()
    }

    require(actual.length == expected.length)

    val maxDifference = actual.zip(expected)
      .map { case (a, b) => math.abs(a - b) }
      .max

    println(s"Nombre de valeurs : ${actual.length}")
    println(s"Écart maximal avec Python : $maxDifference")

    require(
      maxDifference <= 0.000001f,
      "La préparation Scala diffère de celle de Python."
    )

    println("Préparation de l'image Python / Scala : OK")
  }
}