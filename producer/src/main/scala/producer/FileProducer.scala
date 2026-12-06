package producer

import com.typesafe.config.ConfigFactory
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileSystem, FileUtil, Path}
import org.apache.spark.sql.SparkSession

import java.util.{Locale, UUID}
import scala.concurrent.duration.Duration
import scala.util.Random

object FileProducer {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("FastFood Producer")
      .master("local[*]")
      .getOrCreate()

    val sc = spark.sparkContext
    sc.setLogLevel("WARN")

    try {

      // 1. Lit les réglages de application.conf.
      val config = ConfigFactory.load().getConfig("producer")

      val sourceDir = config.getString("source-dir")
      val destinationDir = config.getString("destination-dir")
      val stagingDir = config.getString("staging-dir")
      val batchSize = config.getInt("batch-size")
      val interval = Duration(config.getString("interval"))
      val shuffle = config.getBoolean("shuffle")
      val seed = config.getLong("seed")

      require(batchSize > 0, "batch-size doit être supérieur à zéro.")
      require(interval.isFinite, "interval doit être une durée finie.")

      val pauseMillis = interval.toMillis
      require(pauseMillis >= 0, "interval ne peut pas être négatif.")

      // Identifie cette exécution pour éviter d'écraser
      // les images déposées lors d'une exécution précédente.
      val runId = UUID.randomUUID().toString

      // 2. Crée les dossiers nécessaires.
      // newInstance évite de fermer un FileSystem partagé par Spark.
      val driverFs = FileSystem.newInstance(
        new Path(destinationDir).toUri,
        sc.hadoopConfiguration
      )

      try {
        require(
          driverFs.mkdirs(new Path(destinationDir)),
          "Impossible de créer le dossier destination."
        )

        require(
          driverFs.mkdirs(new Path(stagingDir)),
          "Impossible de créer le dossier staging."
        )
      } finally {
        driverFs.close()
      }

      // 3. Découvre les fichiers dans les cinq sous-dossiers.
      // On conserve uniquement les chemins des images.
      val files = sc.binaryFiles(s"$sourceDir/*/*")
        .keys
        .filter { path =>
          val lower = path.toLowerCase(Locale.ROOT)

          lower.endsWith(".jpg") ||
          lower.endsWith(".jpeg") ||
          lower.endsWith(".png")
        }
        .collect()
        .sorted
        .toSeq

      require(files.nonEmpty, s"Aucune image trouvée dans $sourceDir")

      // 4. Mélange les classes puis constitue les lots.
      val ordered =
        if (shuffle) new Random(seed).shuffle(files)
        else files

      // Limite le nombre d'images uniquement pour les essais.
val maxImages = config.getInt("max-images")
require(maxImages >= 0, "max-images doit être positif ou nul.")

val selected =
  if (maxImages == 0) ordered
  else ordered.take(maxImages)

val batches = selected.grouped(batchSize).toVector

println(s"Images sélectionnées pour cet envoi : ${selected.size}")

      println(s"Images trouvées : ${files.size}")
      println(s"Nombre de lots : ${batches.size}")
      println(s"Destination : $destinationDir")
      println(s"Identifiant d'exécution : $runId")

      // 5. Envoie les lots successivement.
      batches.zipWithIndex.foreach {
        case (batch, index) =>

          println(s"\nLOT ${index + 1}/${batches.size}")

          // Répartit les copies du lot entre les tâches Spark.
          sc.parallelize(
            batch,
            math.min(batch.size, sc.defaultParallelism)
          ).foreachPartition { paths =>

            val conf = new Configuration()

            // Notre projet utilise le système de fichiers local WSL.
            val fs = FileSystem.newInstance(
              new Path(destinationDir).toUri,
              conf
            )

            try {
              fs.setWriteChecksum(false)

              paths.foreach { sourcePath =>

                val source = new Path(sourcePath)

                // Ajoute la classe au nom pour éviter les collisions
                // entre fichiers de classes différentes.
                val className = source.getParent.getName
                  .replace(" ", "_")

                val fileName =
                  s"${runId}__${className}__${source.getName}"

                val staging = new Path(stagingDir, fileName)
                val destination = new Path(destinationDir, fileName)

                // Si Spark réessaie une tâche déjà terminée,
                // on ne republie pas le même fichier.
                if (!fs.exists(destination)) {

                  // Copie complète dans staging.
                  // false : conserve l'image source.
                  // true : remplace un éventuel fichier temporaire
                  // laissé par une tentative interrompue.
                  val copied = FileUtil.copy(
                    fs, source,
                    fs, staging,
                    false, true,
                    conf
                  )

                  if (!copied) {
                    throw new IllegalStateException(
                      s"Échec de copie : $source"
                    )
                  }

                  // Publie ensuite l'image complète dans destination.
                  // staging et destination sont sur le même système
                  // de fichiers local pour permettre ce renommage.
                  if (!fs.rename(staging, destination)) {
                    throw new IllegalStateException(
                      s"Échec de publication : $destination"
                    )
                  }

                  println(s"Image publiée : ${source.getName}")
                }
              }

            } finally {
              fs.close()
            }
          }

          println(s"Lot ${index + 1} terminé.")

          // Attend entre deux lots, mais pas après le dernier.
          if (index < batches.size - 1) {
            Thread.sleep(pauseMillis)
          }
      }

      println("\nToutes les images ont été envoyées.")

    } finally {
      spark.stop()
    }
  }
}