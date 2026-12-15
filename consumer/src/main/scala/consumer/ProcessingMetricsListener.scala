package consumer

import org.apache.spark.sql.streaming.StreamingQueryListener

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths, StandardCopyOption}

// Écoute les événements de la requête Spark pour enregistrer ses performances.
// Cette classe mesure les micro-lots, pas les images individuellement.
class ProcessingMetricsListener(metricsDir: String)
    extends StreamingQueryListener {

  // Crée le dossier des mesures s'il n'existe pas.
  private val directory = Paths.get(metricsDir)
  Files.createDirectories(directory)

  // Spark appelle cette méthode quand la requête démarre.
  override def onQueryStarted(
      event: StreamingQueryListener.QueryStartedEvent
  ): Unit = {
    println("Suivi des performances activé.")
  }

  // Spark appelle cette méthode lorsqu'il publie un bilan de progression.
  override def onQueryProgress(
      event: StreamingQueryListener.QueryProgressEvent
  ): Unit = {

    // Récupère les informations fournies par Spark :
    // numéro du micro-lot, nombre de lignes lues et durées des étapes.
    val progress = event.progress

    // Dans notre flux, une ligne d'entrée correspond à un fichier image.
    // Les bilans sans nouvelle image ne sont pas enregistrés.
    if (progress.numInputRows > 0) {

      // Nomme le fichier avec l'identifiant de la requête
      // et le numéro du micro-lot pour distinguer les mesures.
      val fileName =
        s"${progress.id}-batch-${progress.batchId}.json"

      val destination = directory.resolve(fileName)
      val temporary = directory.resolve(s".$fileName.tmp")

      // Enregistre le bilan Spark complet dans un fichier temporaire.
      Files.write(
        temporary,
        progress.json.getBytes(StandardCharsets.UTF_8)
      )

      // Publie le JSON terminé par un déplacement atomique.
      // Streamlit peut ainsi lire le fichier sans le trouver à moitié écrit.
      Files.move(
        temporary,
        destination,
        StandardCopyOption.ATOMIC_MOVE,
        StandardCopyOption.REPLACE_EXISTING
      )

      // Récupère la durée addBatch, qui couvre le traitement
      // et l'écriture du micro-lot, en millisecondes.
      // Si cette mesure est absente, utilise zéro pour signaler
      // qu'on ne peut pas calculer le débit.
      val duration = Option(
        progress.durationMs.get("addBatch")
      ).map(_.longValue()).getOrElse(0L)

      if (duration > 0) {

        // Calcule le débit sur cette étape :
        // nombre d'images / durée en secondes.
        // On le recalcule plutôt que d'utiliser le débit global de Spark.
        val rate = progress.numInputRows * 1000.0 / duration

        println(
          s"Micro-lot ${progress.batchId} : " +
          s"${progress.numInputRows} images ; " +
          s"traitement/écriture = $duration ms ; " +
          f"débit sur cette étape = $rate%.2f images/s"
        )
      } else {

        // Évite d'afficher un débit trompeur ou de diviser par zéro
        // lorsque la durée est absente ou nulle.
        println(
          s"Micro-lot ${progress.batchId} : " +
          s"${progress.numInputRows} images ; durée inexploitable"
        )
      }
    }
  }

  // Spark appelle cette méthode lorsque la requête se termine,
  // après un arrêt normal ou une erreur.
  override def onQueryTerminated(
      event: StreamingQueryListener.QueryTerminatedEvent
  ): Unit = {
    println("Requête de streaming arrêtée.")
  }
}