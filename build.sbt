// Version de Scala commune au Producer et au Consumer
ThisBuild / scalaVersion := "2.12.18"

ThisBuild / version := "0.1.0"

// Dépendances communes : Spark et lecture de la configuration
lazy val commonSettings = Seq(
  libraryDependencies ++= Seq(
    "org.apache.spark" %% "spark-core" % "3.5.5",
    "org.apache.spark" %% "spark-sql"  % "3.5.5",
    "com.typesafe" % "config" % "1.4.3"
  ),

  // Lance chaque programme dans son propre processus Java
  Compile / run / fork := true,
  // Lance les programmes depuis la racine fastfood-streaming.
// Les chemins data/... et models/... partent donc du même dossier.
Compile / run / baseDirectory := (ThisBuild / baseDirectory).value,

  // Réglage nécessaire pour utiliser Spark avec Java 17
  Compile / run / javaOptions +=
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED"
)

// Premier module : le Producer
lazy val producer = (project in file("producer"))
  .settings(commonSettings)
  .settings(name := "fastfood-producer")

// Deuxième module : le Consumer
lazy val consumer = (project in file("consumer"))
  .settings(commonSettings)
  .settings(
    name := "fastfood-consumer",

    // Permet à Scala de charger et d'exécuter un modèle ONNX.
    libraryDependencies +=
      "com.microsoft.onnxruntime" % "onnxruntime" % "1.23.2"
  )
// Projet principal : permet de compiler les deux modules ensemble
lazy val root = (project in file("."))
  .aggregate(producer, consumer)
  .settings(
    name := "fastfood-streaming",
    publish / skip := true
  )

// Lecture des images WebP, même avec une extension incorrecte.
consumer / libraryDependencies +=
  "com.twelvemonkeys.imageio" % "imageio-webp" % "3.12.0"
