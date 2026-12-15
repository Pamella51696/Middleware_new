@echo off
rem Launcher fuer VideoStreamingServerSim (liest live_sim.bin statt vier Videodateien)
rem Aufruf: STvsssim.bat [port] [live_sim.bin] [reihenfolge]

set OPENCV_ROOT=C:\Userspace\OpenCV\opencv
set OPENCV_JAR=%OPENCV_ROOT%\build\java\opencv-4120.jar
set OPENCV_LIB=%OPENCV_ROOT%\build\java\x64

cd /d "%~dp0"

if not exist VideoStreamingServerSim.class (
    echo VideoStreamingServerSim.class not found - compiling ...
    javac -encoding UTF-8 -cp ".;%OPENCV_JAR%" VideoStreamingServerSim.java || exit /b 1
)

java --enable-native-access=ALL-UNNAMED -Djava.library.path="%OPENCV_LIB%" -cp ".;%OPENCV_JAR%" VideoStreamingServerSim %*
