package consumer

import com.typesafe.config.ConfigFactory
import org.apache.spark.TaskContext
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.streaming.Trigger
import org.apache.spark.sql.types._

import java.sql.Timestamp
import scala.util.control.NonFatal

// Une ligne de résultat par image.
// Si une image est illisible, on conserve une ligne d'erreur.
case class ClassificationResult(
    path: String,
    size_bytes: Long,
    predicted_class: Option[String],
    score: Option[Double],
    status: String,
    error_message: Option[String],
    processed_at: Timestamp
)

object StructuredStreamingConsumer {

  def main(args: Array[String]): Unit = {

    // 1. Configuration du Consumer.
    // Utilise la configuration habituelle, ou celle donnée en argument.
val configName = args.headOption.getOrElse("application")
val config = ConfigFactory.load(configName).getConfig("consumer")

    val inputDir = config.getString("input-dir")
    val outputDir = config.getString("output-dir")
    val checkpointDir = config.getString("checkpoint-dir")
    val modelPath = config.getString("model-path")
    val metadataPath = config.getString("metadata-path")
    val maxFiles = config.getInt("max-files-per-trigger")
    val triggerInterval = config.getString("trigger-interval")
    val triggerMode = config.getString("trigger-mode")

require(
  Set("continuous", "available-now").contains(triggerMode),
  "trigger-mode doit être continuous ou available-now."
)

val selectedTrigger =
  if (triggerMode == "available-now") {
    Trigger.AvailableNow()
  } else {
    Trigger.ProcessingTime(triggerInterval)
  }
    val metricsDir = config.getString("metrics-dir")

    require(maxFiles > 0, "max-files-per-trigger doit être positif.")

    val spark = SparkSession.builder()
      .appName("FastFood Consumer")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    // Permet à Spark de convertir nos objets Scala en lignes.
    import spark.implicits._

    // Enregistre les mesures des micro-lots terminés.
spark.streams.addListener(
  new ProcessingMetricsListener(metricsDir)
)

    try {

      // 2. Vérifie au démarrage que le modèle peut être chargé.
      val modelCheck = new OnnxClassifier(modelPath, metadataPath)

      try {
        println("Modèle ONNX accessible : OK")
      } finally {
        modelCheck.close()
      }

      // 3. Schéma des fichiers images.
      val imageSchema = StructType(Seq(
        StructField("path", StringType),
        StructField("modificationTime", TimestampType),
        StructField("length", LongType),
        StructField("content", BinaryType)
      ))

      val images = spark.readStream
        .format("binaryFile")
        .schema(imageSchema)
        .option("pathGlobFilter", "*.{jpg,jpeg,png}")
        .option("maxFilesPerTrigger", maxFiles)
        .load(inputDir)

      // Chaque élément contient :
      // chemin, taille en octets, contenu de l'image.
      val inputs = images
        .select("path", "length", "content")
        .as[(String, Long, Array[Byte])]

      // 4. Classe les images dans les partitions Spark.
      val predictions = inputs.mapPartitions { rows =>

        if (!rows.hasNext) {
          Iterator.empty

        } else {

          // Un chargement du modèle par partition non vide,
          // et non un chargement pour chaque image.
          val classifier = new OnnxClassifier(
            modelPath,
            metadataPath
          )

          // Ferme le modèle à la fin de la tâche Spark,
          // y compris si la tâche est interrompue.
          TaskContext.get().addTaskCompletionListener[Unit] { _ =>
            classifier.close()
          }

          rows.map {
            case (path, size, content) =>

              try {

                // La prédiction utilise uniquement les pixels.
                val prediction = classifier.predict(content)

                ClassificationResult(
                  path = path,
                  size_bytes = size,
                  predicted_class = Some(prediction.label),
                  score = Some(prediction.score.toDouble),
                  status = "ok",
                  error_message = None,
                  processed_at = new Timestamp(
                    System.currentTimeMillis()
                  )
                )

              } catch {
                case NonFatal(error) =>

                  // Une image problématique ne bloque pas
                  // toutes les autres images du flux.
                  ClassificationResult(
                    path = path,
                    size_bytes = size,
                    predicted_class = None,
                    score = None,
                    status = "error",
                    error_message = Some(
                      Option(error.getMessage)
                        .getOrElse(error.getClass.getSimpleName)
                    ),
                    processed_at = new Timestamp(
                      System.currentTimeMillis()
                    )
                  )
              }
          }
        }
      }

      // 5. Enregistre les nouvelles lignes en Parquet.
      // Horloge monotone : mesure le temps écoulé,
// indépendamment des corrections de l'heure système.
val startNanos = System.nanoTime()
      val query = predictions.writeStream
        .format("parquet")
        .outputMode("append")
        .option("path", outputDir)
        .option(
          "checkpointLocation",
          s"$checkpointDir/classification"
        )
        .trigger(selectedTrigger)
        .start()

      println(s"Consumer : surveillance de $inputDir")
      println(s"Prédictions Parquet : $outputDir")
      println("Pour arrêter : Ctrl + C")

      query.awaitTermination()
      if (triggerMode == "available-now") {

  val elapsedSeconds =
    (System.nanoTime() - startNanos) / 1000000000.0

  println(
    f"Traitement des fichiers disponibles terminé en $elapsedSeconds%.3f secondes."
  )
}

    } finally {
      spark.stop()
    }
  }
}