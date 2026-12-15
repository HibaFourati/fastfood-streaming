package consumer

import com.typesafe.config.ConfigFactory
import java.nio.file.{Files, Paths}
import javax.imageio.ImageIO
import scala.collection.JavaConverters._

object CheckImageReading {

  def main(args: Array[String]): Unit = {

    val config = ConfigFactory
      .load("consumer-prepare-train")
      .getConfig("consumer")

    val folder = Paths.get(config.getString("input-dir"))

    require(
      ImageIO.getImageReadersByFormatName("WEBP").hasNext,
      "Aucun lecteur WebP disponible."
    )

    val files = Files.list(folder)

    val imagePath = try {
      files.iterator().asScala.find { path =>
        path.getFileName.toString.endsWith(
          "__Hot_Dog__Hot Dog - Train (59).jpg"
        )
      }.getOrElse {
        throw new IllegalStateException("Image de contrôle introuvable.")
      }
    } finally {
      files.close()
    }

    val features = ImagePreprocessing.prepareImage(
      Files.readAllBytes(imagePath)
    )

    require(features.length == 3072)
    require(features.forall { value =>
      !value.isNaN &&
      !value.isInfinity &&
      value >= 0.0f &&
      value <= 1.0f
    })

    println(s"Image : ${imagePath.getFileName}")
    println(s"Nombre de valeurs : ${features.length}")
    println("Lecture WebP et préparation Scala : OK")
  }
}
