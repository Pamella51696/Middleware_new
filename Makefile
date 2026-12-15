
OPENCV_ROOT := C:/Userspace/OpenCV/opencv
#OPENCV_JAR := $(OPENCV_ROOT)/build/java/opencv-4120.jar
OPENCV_JAR := $(OPENCV_ROOT)/build/java/opencv-4.9.0-0.jar
OPENCV_LIB := $(OPENCV_ROOT)/build/java/x64

ifeq ($(USER),mh96160)
ifeq ($(CYGWIN_ENV),1)
else
# regular debian install (in my case: MX linux based on Debian 13 'trixie')	
OPENCV_JAR := /usr/share/java/opencv4/opencv-4100.jar
OPENCV_LIB := /usr/lib/jni
PARM := --enable-native-access=ALL-UNNAMED
endif
endif

ifeq ($(OS),Windows_NT)
CP := .;$(OPENCV_JAR)
else
CP := .:$(OPENCV_JAR)
endif


%.class : %.java
	@echo "$(CP)"
	javac -sourcepath "" -cp "$(CP)" $<

all : VideoStreamingClient.class VideoStreamingServer.class VideoStreamingServerSim.class

# optionaler Vision-Dienst (VisionBridge.java, nur aktiv mit -Dvision=on)
VideoStreamingServerSim.class VideoStreamingServerFFmpeg.class : VisionBridge.class

clean :
	rm -f -v *.class

runserver : VideoStreamingServer.class
	java --enable-native-access=ALL-UNNAMED -Djava.library.path="$(OPENCV_LIB)" -cp "$(CP)" VideoStreamingServer
	#java -Djava.library.path="$(OPENCV_LIB)" -cp "$(CP)" VideoStreamingServer sample.mp4 8080
	#java $(PARM) -Djava.library.path="$(OPENCV_LIB)" -cp "$(CP)" VideoStreamingServer

runsimserver : VideoStreamingServerSim.class
	java --enable-native-access=ALL-UNNAMED -Djava.library.path="$(OPENCV_LIB)" -cp "$(CP)" VideoStreamingServerSim 9090 live_sim.bin

runclient : VideoStreamingClient.class
	java -cp "$(CP)" VideoStreamingClient localhost 8080

install : all
	if [ -d /opt/STvss ]; then rm -r -v /opt/STvss; fi
	mkdir -p -v /opt/STvss
	cp -v *.class /opt/STvss
	cp -v right.mov left.mov front.mov rear.mov /opt/STvss
	cp -v STvss /usr/local/bin

uninstall:
	rm -v -r /opt/STvss


# Installiert zusaetzlich den live_sim.bin-Server (funktioniert auch ohne vorheriges make install)
installsim : all
	mkdir -p -v /opt/STvss
	cp -v *.class live_sim.bin /opt/STvss
	cp -v STvsssim /usr/local/bin
	chmod +x /usr/local/bin/STvsssim
