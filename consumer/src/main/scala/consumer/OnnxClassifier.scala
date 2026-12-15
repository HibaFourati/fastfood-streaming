package consumer

import ai.onnxruntime.{OnnxTensor, OrtEnvironment, OrtSession}
import com.typesafe.config.ConfigFactory

import java.io.File
import java.util.Collections
import scala.collection.JavaConverters._

// Classe prédite et score associé, renvoyés au Consumer.
case class Prediction(label: String, score: Float)

// Charge un modèle déjà entraîné pour classer des images.
// Chaque instance conserve sa session et peut traiter plusieurs images.
class OnnxClassifier(
    modelPath: String,
    metadataPath: String
) extends AutoCloseable {

  // Récupère l'environnement partagé utilisé par ONNX Runtime.
  private val environment = OrtEnvironment.getEnvironment()

  // Lit les métadonnées exportées par Python avec le modèle.
  private val metadata = ConfigFactory.parseFile(
    new File(metadataPath)
  )

  // Récupère l'ordre des classes dans les scores de sortie.
  // asScala convertit la liste Java pour pouvoir l'utiliser en Scala.
  private val classes = metadata
    .getStringList("classes")
    .asScala
    .toVector

  // Vérifie que la taille indiquée dans le JSON correspond
  // à celle utilisée par notre préparation Scala.
  require(
    metadata.getInt("image_size") == ImagePreprocessing.ImageSize,
    "La taille des images ne correspond pas au modèle."
  )

  // Ouvre une session à partir du fichier ONNX.
  // Le modèle est chargé ici, sans refaire son entraînement.
  private val session = {
    val options = new OrtSession.SessionOptions()

    try {
      environment.createSession(modelPath, options)
    } finally {
      // Les options peuvent être libérées après la création de la session.
      options.close()
    }
  }

  // Prépare et classe une image à partir de son chemin.
  // Cette version sert notamment aux tests sur un fichier précis.
  def predict(imagePath: String): Prediction = {
    predictFeatures(ImagePreprocessing.prepareImage(imagePath))
  }

  // Prépare et classe une image à partir des octets lus par Spark.
  // C'est cette version que le Consumer de streaming utilise.
  def predict(content: Array[Byte]): Prediction = {
    predictFeatures(ImagePreprocessing.prepareImage(content))
  }

  // Exécute le modèle sur les valeurs numériques de l'image.
  private def predictFeatures(features: Array[Float]): Prediction = {

    // Place les 3 072 valeurs dans une entrée à deux dimensions :
    // une ligne pour l'image, avec une colonne par valeur.
    // Le tenseur est le format de données attendu par ONNX Runtime.
    val tensor = OnnxTensor.createTensor(
      environment,
      Array(features)
    )

    try {
      // Envoie le tenseur à l'entrée nommée "features" dans le modèle.
      // La session renvoie les sorties calculées pour cette image.
      val results = session.run(
        Collections.singletonMap("features", tensor)
      )

      try {
        // Récupère la classe choisie par le modèle.
        // L'indice 0 correspond à la seule image envoyée ici.
        val label = results.get("label").get()
          .getValue
          .asInstanceOf[Array[String]](0)

        // Récupère les scores des cinq classes pour cette image.
        val scores = results.get("probabilities").get()
          .getValue
          .asInstanceOf[Array[Array[Float]]](0)

        require(
          scores.length == classes.length,
          "Le nombre de scores ne correspond pas aux classes."
        )

        // Retrouve la position de la classe prédite grâce à l'ordre du JSON.
        // Cette position permet de sélectionner le score correspondant.
        val classIndex = classes.indexOf(label)

        require(classIndex >= 0, s"Classe inconnue : $label")

        // Renvoie le résultat en mémoire au programme appelant.
        // Ce fichier n'écrit pas de Parquet : le Consumer s'en charge.
        Prediction(label, scores(classIndex))

      } finally {
        // Libère les sorties ONNX après leur lecture, même en cas d'erreur.
        results.close()
      }

    } finally {
      // Libère le tenseur d'entrée après chaque prédiction.
      tensor.close()
    }
  }

  // Ferme la session lorsque cette instance n'est plus utilisée.
  // Dans le Consumer, la fermeture a lieu à la fin de la tâche Spark.
  override def close(): Unit = {
    session.close()
  }
}


// Programme de test indépendant du flux de streaming.
object CheckClassifier {

  def main(args: Array[String]): Unit = {

    // Charge le modèle et les métadonnées enregistrés dans models/.
    val classifier = new OnnxClassifier(
      "models/fastfood_model.onnx",
      "models/fastfood_metadata.json"
    )

    try {
      // Choisit une image précise pour vérifier l'exécution du classificateur.
      val imagePath =
        "data/Source/Valid/Burger/Burger-Valid (1).jpeg"

      val prediction = classifier.predict(imagePath)

      // Affiche la réponse du modèle et convertit le score en pourcentage.
      // Une exécution réussie ne garantit pas une bonne classification.
      println(s"Image : $imagePath")
      println(s"Classe prédite : ${prediction.label}")
      println(f"Score du modèle : ${prediction.score * 100}%.2f %%")

    } finally {
      classifier.close()
    }
  }
}