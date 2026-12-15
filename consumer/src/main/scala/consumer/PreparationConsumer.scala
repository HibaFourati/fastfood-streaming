package consumer

import com.typesafe.config.ConfigFactory
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.streaming.Trigger
import org.apache.spark.sql.types._

import java.sql.Timestamp
import scala.util.control.NonFatal

// Une ligne par image préparée, avec ses valeurs numériques
// et sa vraie catégorie pour l'apprentissage ou la validation.
case class PreparedImage(
    path: String,
    source_name: String,
    dataset_split: String,
    label: Option[String],
    features: Seq[Float],
    size_bytes: Long,
    status: String,
    error_message: Option[String],
    preparation_ms: Double,
    processed_at: Timestamp
)

object PreparationConsumer {

  def main(args: Array[String]): Unit = {

    // La configuration doit être indiquée au lancement :
    // consumer-prepare-train ou consumer-prepare-valid.
    require(
      args.length == 1,
      "Indiquer consumer-prepare-train ou consumer-prepare-valid."
    )

    val config = ConfigFactory
      .load(args(0))
      .getConfig("consumer")

    // Récupère les dossiers et les paramètres de préparation.
    val inputDir = config.getString("input-dir")
    val outputDir = config.getString("output-dir")
    val checkpointDir = config.getString("checkpoint-dir")
    val metricsDir = config.getString("metrics-dir")
    val datasetSplit = config.getString("dataset-split")
    val maxFiles = config.getInt("max-files-per-trigger")

    // Garde Train et Valid identifiés séparément dans les résultats.
    require(
      Set("Train", "Valid").contains(datasetSplit),
      "Ce programme prépare uniquement Train ou Valid."
    )

    require(maxFiles > 0, "La limite de fichiers doit être positive.")

    // Cette étape traite les fichiers disponibles puis s'arrête.
    require(
      config.getString("trigger-mode") == "available-now",
      "La préparation doit utiliser available-now."
    )

    // Lance Spark sur l'ordinateur local avec les cœurs disponibles.
    val spark = SparkSession.builder()
      .appName(s"FastFood Preparation $datasetSplit")
      .master("local[*]")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    // Permet les conversions entre les lignes Spark et nos objets Scala.
    import spark.implicits._

    try {

      // Enregistre les performances de chaque micro-lot.
      spark.streams.addListener(
        new ProcessingMetricsListener(metricsDir)
      )

      // Décrit les informations fournies par la lecture des fichiers.
      val imageSchema = StructType(Seq(
        StructField("path", StringType),
        StructField("modificationTime", TimestampType),
        StructField("length", LongType),
        StructField("content", BinaryType)
      ))

      // Configure la lecture des images dans le dossier d'entrée.
      // Chaque élément conserve le chemin, la taille et les octets du fichier.
      // La lecture effective commencera avec start(), plus bas.
      val inputs = spark.readStream
        .format("binaryFile")
        .schema(imageSchema)
        .option("pathGlobFilter", "*.{jpg,jpeg,png}")
        .option("maxFilesPerTrigger", maxFiles)
        .load(inputDir)
        .select("path", "length", "content")
        .as[(String, Long, Array[Byte])]

      // Prépare chaque image sans charger de modèle et sans prédire sa classe.
      val prepared = inputs.map {
        case (path, size, content) =>

          // Mesure la récupération de l'étiquette et la préparation des pixels.
          // La lecture initiale du fichier et l'écriture Parquet sont exclues.
          val startNanos = System.nanoTime()

          try {

            // Le Producer conserve la vraie catégorie dans le nom publié :
            // identifiant__classe__nom-original.jpeg.
            // Le chemin Hadoop permet de récupérer le nom même avec des espaces.
            val publishedName = new org.apache.hadoop.fs.Path(path).getName
            val parts = publishedName.split("__", 3)

            require(
              parts.length == 3,
              s"Nom non conforme au Producer : $publishedName"
            )

            // Retrouve les noms des catégories à partir du nom publié.
            // Le Producer remplace notamment l'espace de Hot Dog par un tiret bas.
            val classNames = Map(
              "Burger" -> "Burger",
              "Donut" -> "Donut",
              "Hot_Dog" -> "Hot Dog",
              "Pizza" -> "Pizza",
              "Taco" -> "Taco"
            )

            // Cette étiquette vient de la catégorie connue dans le dataset.
            // Elle servira de bonne réponse à Python, ce n'est pas une prédiction.
            val label = classNames.getOrElse(
              parts(1),
              throw new IllegalArgumentException(
                s"Étiquette inconnue : ${parts(1)}"
              )
            )

            // Transforme l'image en 32 × 32 pixels RGB normalisés,
            // puis rassemble les valeurs dans un tableau.
            val features = ImagePreprocessing.prepareImage(content)

            // Vérifie que l'image possède les 3 072 valeurs attendues.
            require(
              features.length ==
                ImagePreprocessing.ImageSize *
                ImagePreprocessing.ImageSize * 3,
              "Nombre de caractéristiques inattendu."
            )

            // Convertit le temps écoulé en millisecondes.
            val preparationMs =
              (System.nanoTime() - startNanos) / 1000000.0

            // Construit la ligne que Python lira dans Output :
            // valeurs numériques, vraie catégorie et ensemble Train ou Valid.
            PreparedImage(
              path = path,
              source_name = parts(2),
              dataset_split = datasetSplit,
              label = Some(label),
              features = features.toVector,
              size_bytes = size,
              status = "ok",
              error_message = None,
              preparation_ms = preparationMs,
              processed_at = new Timestamp(
                System.currentTimeMillis()
              )
            )

          } catch {
            case NonFatal(error) =>

              // Une image problématique produit une ligne d'erreur
              // sans interrompre la préparation des autres images.
              val preparationMs =
                (System.nanoTime() - startNanos) / 1000000.0

              PreparedImage(
                path = path,
                source_name = path,
                dataset_split = datasetSplit,
                label = None,
                features = Vector.empty[Float],
                size_bytes = size,
                status = "error",
                error_message = Some(
                  Option(error.getMessage)
                    .getOrElse(error.getClass.getSimpleName)
                ),
                preparation_ms = preparationMs,
                processed_at = new Timestamp(
                  System.currentTimeMillis()
                )
              )
          }
      }

      // Chronomètre la requête complète de préparation,
      // après l'initialisation de Spark.
      val startNanos = System.nanoTime()

      // Démarre la préparation et enregistre les lignes en Parquet.
      // Le checkpoint conserve la progression pour une éventuelle reprise.
      // AvailableNow peut répartir les fichiers en plusieurs micro-lots,
      // selon la limite maxFiles, puis termine la requête.
      val query = prepared.writeStream
        .format("parquet")
        .outputMode("append")
        .option("path", outputDir)
        .option(
          "checkpointLocation",
          s"$checkpointDir/preparation"
        )
        .trigger(Trigger.AvailableNow())
        .start()

      println(s"Préparation de : $datasetSplit")
      println(s"Entrée : $inputDir")
      println(s"Output préparé : $outputDir")
      println("Aucun modèle chargé pendant cette étape.")

      // Attend la fin du traitement des fichiers disponibles.
      query.awaitTermination()

      val elapsedSeconds =
        (System.nanoTime() - startNanos) / 1000000000.0

      println(
        f"Préparation $datasetSplit terminée en $elapsedSeconds%.3f secondes."
      )

      // L'entraînement Python se lance séparément après cette préparation.

    } finally {
      // Libère les ressources Spark à la sortie du programme.
      spark.stop()
    }
  }
}