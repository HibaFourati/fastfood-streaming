package consumer

import com.typesafe.config.ConfigFactory
import org.apache.spark.TaskContext
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.streaming.Trigger
import org.apache.spark.sql.types._

import java.sql.Timestamp
import scala.util.control.NonFatal

// Structure du résultat enregistré pour chaque image.
// Option permet de laisser la classe et le score absents en cas d'erreur.
case class ClassificationResult(
    path: String,
    size_bytes: Long,
    predicted_class: Option[String],
    score: Option[Double],
    status: String,
    error_message: Option[String],
    processed_at: Timestamp,
    processing_ms: Double
)

object StructuredStreamingConsumer {

  def main(args: Array[String]): Unit = {

    // Charge la configuration passée en argument, par exemple consumer-demo.
    // Sans argument, utilise application.conf.
    val configName = args.headOption.getOrElse("application")
    val config = ConfigFactory.load(configName).getConfig("consumer")

    // Récupère les chemins et les réglages du traitement.
    val inputDir = config.getString("input-dir")
    val outputDir = config.getString("output-dir")
    val checkpointDir = config.getString("checkpoint-dir")
    val modelPath = config.getString("model-path")
    val metadataPath = config.getString("metadata-path")
    val maxFiles = config.getInt("max-files-per-trigger")
    val triggerInterval = config.getString("trigger-interval")
    val triggerMode = config.getString("trigger-mode")
    val metricsDir = config.getString("metrics-dir")

    // Vérifie les paramètres avant de démarrer Spark.
    require(maxFiles > 0, "max-files-per-trigger doit être positif.")

    require(
      Set("continuous", "available-now").contains(triggerMode),
      "trigger-mode doit être continuous ou available-now."
    )

    // available-now traite les fichiers disponibles puis s'arrête.
    // continuous est le nom choisi dans notre configuration :
    // il utilise des micro-lots avec une cadence définie par triggerInterval.
    val selectedTrigger =
      if (triggerMode == "available-now") {
        Trigger.AvailableNow()
      } else {
        Trigger.ProcessingTime(triggerInterval)
      }

    // Lance Spark sur l'ordinateur local en utilisant les cœurs disponibles.
    val spark = SparkSession.builder()
      .appName("FastFood Consumer")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    // Fournit les conversions entre les lignes Spark et nos objets Scala.
    import spark.implicits._

    try {

      // Récupère les mesures Spark à la fin de chaque micro-lot.
      spark.streams.addListener(
        new ProcessingMetricsListener(metricsDir)
      )

      // Vérifie dès le démarrage que le modèle et ses métadonnées
      // peuvent être chargés. Ce classificateur sert uniquement au contrôle.
      val modelCheck = new OnnxClassifier(
        modelPath,
        metadataPath
      )

      try {
        println("Modèle ONNX accessible : OK")
      } finally {
        modelCheck.close()
      }

      // Décrit les informations renvoyées par la lecture d'un fichier :
      // chemin, date de modification, taille et contenu en octets.
      val imageSchema = StructType(Seq(
        StructField("path", StringType),
        StructField("modificationTime", TimestampType),
        StructField("length", LongType),
        StructField("content", BinaryType)
      ))

      // Configure la surveillance du dossier d'entrée.
      // maxFiles limite le nombre de nouveaux fichiers par micro-lot.
      // Le traitement démarrera lors de l'appel à start(), plus bas.
      val images = spark.readStream
        .format("binaryFile")
        .schema(imageSchema)
        .option("pathGlobFilter", "*.{jpg,jpeg,png}")
        .option("maxFilesPerTrigger", maxFiles)
        .load(inputDir)

      // Conserve uniquement le chemin, la taille et les octets de l'image.
      val inputs = images
        .select("path", "length", "content")
        .as[(String, Long, Array[Byte])]

      // Applique la classification à chaque partition organisée par Spark.
      // Plusieurs partitions peuvent travailler en parallèle.
      val predictions = inputs.mapPartitions { rows =>

        // Une partition vide n'a besoin ni de modèle ni de résultat.
        if (!rows.hasNext) {
          Iterator.empty
        } else {

          // Charge le modèle une fois pour cette partition,
          // puis le réutilise pour toutes ses images.
          val classifier = new OnnxClassifier(
            modelPath,
            metadataPath
          )

          // Libère le modèle à la fin de la tâche Spark,
          // même si cette tâche échoue ou est interrompue.
          TaskContext.get().addTaskCompletionListener[Unit] { _ =>
            classifier.close()
          }

          // Traite les images de cette partition l'une après l'autre.
          rows.map {
            case (path, size, content) =>

              // Mesure la durée de préparation et de prédiction d'une image.
              // La lecture initiale du fichier et le chargement du modèle
              // ont lieu avant ce chronomètre.
              val imageStartNanos = System.nanoTime()

              val result = try {

                // Le classificateur prépare les pixels puis exécute ONNX.
                // Il utilise le contenu de l'image pour prédire sa classe.
                val prediction = classifier.predict(content)

                // Convertit les nanosecondes écoulées en millisecondes.
                // L'écriture du résultat en Parquet n'est pas comprise.
                val processingMs =
                  (System.nanoTime() - imageStartNanos) / 1000000.0

                // Construit une ligne de résultat en mémoire.
                // Le statut ok indique que la prédiction a été exécutée,
                // sans garantir que la classe choisie soit correcte.
                ClassificationResult(
                  path = path,
                  size_bytes = size,
                  predicted_class = Some(prediction.label),
                  score = Some(prediction.score.toDouble),
                  status = "ok",
                  error_message = None,
                  processed_at = new Timestamp(
                    System.currentTimeMillis()
                  ),
                  processing_ms = processingMs
                )

              } catch {
                case NonFatal(error) =>

                  // En cas d'erreur sur cette image, conserve une ligne
                  // d'échec et laisse le traitement passer aux suivantes.
                  val processingMs =
                    (System.nanoTime() - imageStartNanos) / 1000000.0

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
                    ),
                    processing_ms = processingMs
                  )
              }

              // Affiche le statut et la durée individuelle dans le terminal.
              println(
                f"Image : ${result.path} | " +
                f"statut : ${result.status} | " +
                f"préparation/prédiction : ${result.processing_ms}%.3f ms"
              )

              // Renvoie la ligne qui sera enregistrée par writeStream.
              result
          }
        }
      }

      // Chronomètre la requête depuis son lancement jusqu'à sa fin.
      // Ce chronomètre commence après l'initialisation de Spark
      // et la vérification du modèle.
      val queryStartNanos = System.nanoTime()

      // Démarre le flux et ajoute les nouveaux résultats en Parquet.
      // Le checkpoint conserve la progression pour reprendre après un arrêt.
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
      println("Durée individuelle enregistrée dans processing_ms")
      println("Pour arrêter : Ctrl + C")

      // Garde le programme actif tant que la requête tourne.
      // En mode continu, le Consumer attend les nouvelles arrivées.
      query.awaitTermination()

      // En mode available-now, affiche le temps global une fois
      // tous les fichiers de cet essai traités et la requête terminée.
      if (triggerMode == "available-now") {
        val elapsedSeconds =
          (System.nanoTime() - queryStartNanos) / 1000000000.0

        println(
          f"Traitement des fichiers disponibles terminé en $elapsedSeconds%.3f secondes."
        )
      }

    } finally {
      // Libère les ressources Spark à la sortie du programme.
      spark.stop()
    }
  }
}