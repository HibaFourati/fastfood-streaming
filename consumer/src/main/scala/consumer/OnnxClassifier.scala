package consumer

import ai.onnxruntime.{OnnxTensor, OrtEnvironment, OrtSession}
import com.typesafe.config.ConfigFactory

import java.io.File
import java.util.Collections
import scala.collection.JavaConverters._

// Résultat produit pour une image.
case class Prediction(label: String, score: Float)

// Charge le modèle une fois, puis permet de classer plusieurs images.
class OnnxClassifier(
    modelPath: String,
    metadataPath: String
) extends AutoCloseable {

  private val environment = OrtEnvironment.getEnvironment()

  // Lit le JSON exporté par Python.
  private val metadata = ConfigFactory.parseFile(
    new File(metadataPath)
  )

  private val classes = metadata
    .getStringList("classes")
    .asScala
    .toVector

  // Vérifie que le modèle utilise la taille prévue.
  require(
    metadata.getInt("image_size") == ImagePreprocessing.ImageSize,
    "La taille des images ne correspond pas au modèle."
  )

  // Charge le modèle ONNX.
  private val session = {
    val options = new OrtSession.SessionOptions()

    try {
      environment.createSession(modelPath, options)
    } finally {
      options.close()
    }
  }

    // Classe une image à partir de son chemin.
  // Cette méthode reste utile pour nos tests.
  def predict(imagePath: String): Prediction = {
    predictFeatures(ImagePreprocessing.prepareImage(imagePath))
  }

  // Classe une image à partir des octets lus par Spark.
  def predict(content: Array[Byte]): Prediction = {
    predictFeatures(ImagePreprocessing.prepareImage(content))
  }

  // Exécution du modèle, commune aux deux méthodes.
  private def predictFeatures(features: Array[Float]): Prediction = {

    // 2. Prépare le tableau attendu par ONNX.
    val tensor = OnnxTensor.createTensor(
      environment,
      Array(features)
    )

    try {
      // 3. Exécute le modèle.
      val results = session.run(
        Collections.singletonMap("features", tensor)
      )

      try {
        val label = results.get("label").get()
          .getValue
          .asInstanceOf[Array[String]](0)

        val scores = results.get("probabilities").get()
          .getValue
          .asInstanceOf[Array[Array[Float]]](0)

        require(
          scores.length == classes.length,
          "Le nombre de scores ne correspond pas aux classes."
        )

        // Le JSON donne l'ordre des classes dans les scores.
        val classIndex = classes.indexOf(label)

        require(classIndex >= 0, s"Classe inconnue : $label")

        Prediction(label, scores(classIndex))

      } finally {
        results.close()
      }

    } finally {
      tensor.close()
    }
  }

  // Libère le modèle quand le programme n'en a plus besoin.
  override def close(): Unit = {
    session.close()
  }
}


// Petit programme pour tester le classificateur.
object CheckClassifier {

  def main(args: Array[String]): Unit = {

    val classifier = new OnnxClassifier(
      "models/fastfood_model.onnx",
      "models/fastfood_metadata.json"
    )

    try {
      val imagePath =
        "data/Source/Valid/Burger/Burger-Valid (1).jpeg"

      val prediction = classifier.predict(imagePath)

      println(s"Image : $imagePath")
      println(s"Classe prédite : ${prediction.label}")
      println(f"Score du modèle : ${prediction.score * 100}%.2f %%")

    } finally {
      classifier.close()
    }
  }
}