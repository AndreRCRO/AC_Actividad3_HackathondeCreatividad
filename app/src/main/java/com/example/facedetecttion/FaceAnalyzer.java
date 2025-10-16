package com.example.facedetecttion;

import android.util.Log;

import androidx.annotation.NonNull;
import androidx.annotation.OptIn;
import androidx.camera.core.ExperimentalGetImage;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;

import java.util.List;

public class FaceAnalyzer implements ImageAnalysis.Analyzer {

    public interface EmotionListener {
        void onEmotionDetected(String emotion);
    }

    private final EmotionListener listener;
    private final FaceDetector detector;

    public FaceAnalyzer(EmotionListener listener) {
        this.listener = listener;

        FaceDetectorOptions options =
                new FaceDetectorOptions.Builder()
                        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                        .enableTracking()
                        .build();

        detector = FaceDetection.getClient(options);
    }

    @OptIn(markerClass = ExperimentalGetImage.class)
    @Override
    public void analyze(@NonNull ImageProxy imageProxy) {
        if (imageProxy.getImage() == null) {
            imageProxy.close();
            return;
        }

        InputImage image = InputImage.fromMediaImage(
                imageProxy.getImage(),
                imageProxy.getImageInfo().getRotationDegrees()
        );

        detector.process(image)
                .addOnSuccessListener(faces -> processFaces(faces))
                .addOnFailureListener(e -> Log.e("FaceAnalyzer", "Error: " + e.getMessage()))
                .addOnCompleteListener(task -> imageProxy.close());
    }

    private void processFaces(List<Face> faces) {
        if (faces.isEmpty()) {
            listener.onEmotionDetected("Sin rostro");
            return;
        }

        for (Face face : faces) {
            Float smileProb = face.getSmilingProbability();
            Float leftEye = face.getLeftEyeOpenProbability();
            Float rightEye = face.getRightEyeOpenProbability();

            if (smileProb == null) smileProb = -1f;
            if (leftEye == null) leftEye = -1f;
            if (rightEye == null) rightEye = -1f;

            String emotion;

            if (smileProb > 0.6) {
                emotion = "😊 Feliz";
            } else if (smileProb < 0.3 && leftEye < 0.5 && rightEye < 0.5) {
                emotion = "😞 Triste";
            } else {
                emotion = "😐 Neutral";
            }

            listener.onEmotionDetected(emotion);
        }
    }
}
