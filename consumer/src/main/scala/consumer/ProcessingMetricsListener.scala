package consumer

import org.apache.spark.sql.streaming.StreamingQueryListener

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths, StandardCopyOption}

class ProcessingMetricsListener(metricsDir: String)
    extends StreamingQueryListener {

  private val directory = Paths.get(metricsDir)
  Files.createDirectories(directory)

  override def onQueryStarted(
      event: StreamingQueryListener.QueryStartedEvent
  ): Unit = {
    println("Suivi des performances activé.")
  }

  override def onQueryProgress(
      event: StreamingQueryListener.QueryProgressEvent
  ): Unit = {

    val progress = event.progress

    // Ignore les micro-lots qui n'ont lu aucune image.
    if (progress.numInputRows > 0) {

      // Spark fournit les mesures du micro-lot en JSON.
      // L'identifiant de la requête et le numéro du lot
      // permettent de distinguer les fichiers de mesures.
      val fileName =
        s"${progress.id}-batch-${progress.batchId}.json"

      val destination = directory.resolve(fileName)
      val temporary = directory.resolve(s".$fileName.tmp")

      Files.write(
        temporary,
        progress.json.getBytes(StandardCharsets.UTF_8)
      )

      // Publie le fichier seulement quand son écriture est finie.
      Files.move(
        temporary,
        destination,
        StandardCopyOption.ATOMIC_MOVE,
        StandardCopyOption.REPLACE_EXISTING
      )

            // Mesure limitée à l'étape de traitement/écriture.
      // N'utilise pas le débit Spark lorsque triggerExecution est nul.
      val duration = Option(
        progress.durationMs.get("addBatch")
      ).map(_.longValue()).getOrElse(0L)

      if (duration > 0) {
        val rate = progress.numInputRows * 1000.0 / duration

        println(
          s"Micro-lot ${progress.batchId} : " +
          s"${progress.numInputRows} images ; " +
          s"traitement/écriture = $duration ms ; " +
          f"débit sur cette étape = $rate%.2f images/s"
        )
      } else {
        println(
          s"Micro-lot ${progress.batchId} : " +
          s"${progress.numInputRows} images ; durée inexploitable"
        )
      }
    }
  }

  override def onQueryTerminated(
      event: StreamingQueryListener.QueryTerminatedEvent
  ): Unit = {
    println("Requête de streaming arrêtée.")
  }
}