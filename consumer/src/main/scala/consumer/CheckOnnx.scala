package consumer

import ai.onnxruntime.{OnnxTensor, OrtEnvironment, OrtSession}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}
import java.util.Collections

object CheckOnnx {

  // Lit un petit fichier texte de notre test.
  def readText(path: String): String = {
    new String(
      Files.readAllBytes(Paths.get(path)),
      StandardCharsets.UTF_8
    ).trim
  }

  def main(args: Array[String]): Unit = {

    // 1. Récupère les nombres préparés par Python.
    val features = readText("models/check_input.csv")
      .split(",")
      .map(_.toFloat)

    require(
      features.length == 3072,
      "Une image doit contenir 3 072 valeurs."
    )

    // Récupère les résultats Python auxquels on va se comparer.
    val expectedLabel = readText("models/check_expected_label.txt")

    val expectedScores = readText("models/check_expected_scores.csv")
      .split(",")
      .map(_.toFloat)

    val environment = OrtEnvironment.getEnvironment()
    val options = new OrtSession.SessionOptions()

    try {

      // 2. Charge le modèle ONNX.
      val session = environment.createSession(
        "models/check_model.onnx",
        options
      )

      try {

        // Le modèle attend un tableau :
        // une ligne par image, 3 072 valeurs par ligne.
        val tensor = OnnxTensor.createTensor(
          environment,
          Array(features)
        )

        try {

          // 3. Exécute la prédiction.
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

            println(s"Classe prédite en Python : $expectedLabel")
            println(s"Classe prédite en Scala  : $label")
            println(s"Scores Scala : ${scores.mkString(", ")}")

            // 4. Compare les classes et les scores.
            val sameLabel = label == expectedLabel

            val sameScores =
              scores.length == expectedScores.length &&
              scores.zip(expectedScores).forall {
                case (actual, expected) =>
                  math.abs(actual - expected) <= 0.00001
              }

            require(sameLabel, "Les classes prédites diffèrent.")
            require(sameScores, "Les scores diffèrent.")

            println("Test Python → ONNX → Scala : OK")

          } finally {
            results.close()
          }

        } finally {
          tensor.close()
        }

      } finally {
        session.close()
      }

    } finally {
      options.close()
      environment.close()
    }
  }
}