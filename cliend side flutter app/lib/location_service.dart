import 'dart:async';
import 'package:geolocator/geolocator.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_messaging/firebase_messaging.dart';

class LocationService {
  late final FirebaseFirestore _db;
  late final FirebaseMessaging _messaging;
  
  StreamSubscription<Position>? _positionStreamSubscription;
  String? _fcmToken;
  String? _userId;

  Future<void> startTracking() async {
    _db = FirebaseFirestore.instance;
    _messaging = FirebaseMessaging.instance;

    bool serviceEnabled;
    LocationPermission permission;

    // Test if location services are enabled.
    serviceEnabled = await Geolocator.isLocationServiceEnabled();
    if (!serviceEnabled) {
      return Future.error('Location services are disabled.');
    }

    permission = await Geolocator.checkPermission();
    if (permission == LocationPermission.denied) {
      permission = await Geolocator.requestPermission();
      if (permission == LocationPermission.denied) {
        return Future.error('Location permissions are denied');
      }
    }
    
    if (permission == LocationPermission.deniedForever) {
      return Future.error('Location permissions are permanently denied.');
    }

    // Get FCM Token to identify this device
    try {
      _fcmToken = await _messaging.getToken();
      _userId = _fcmToken; // Using token as document ID for simplicity
    } catch (e) {
      print("Failed to get FCM token (Firebase may not be fully configured): $e");
      return Future.error('Firebase not configured correctly.');
    }

    if (_fcmToken != null) {
      // Send initial location
      Position initialPosition = await Geolocator.getCurrentPosition();
      await _updateLocationInFirestore(initialPosition);

      // Listen for location changes
      const LocationSettings locationSettings = LocationSettings(
        accuracy: LocationAccuracy.high,
        distanceFilter: 10, // update every 10 meters
      );
      
      _positionStreamSubscription = Geolocator.getPositionStream(locationSettings: locationSettings)
          .listen((Position? position) {
        if (position != null) {
          _updateLocationInFirestore(position);
        }
      });
    }
  }

  Future<void> _updateLocationInFirestore(Position position) async {
    if (_userId == null || _fcmToken == null) return;
    
    try {
      await _db.collection('users').doc(_userId).set({
        'latitude': position.latitude,
        'longitude': position.longitude,
        'fcmToken': _fcmToken,
        'lastUpdated': FieldValue.serverTimestamp(),
      }, SetOptions(merge: true));
      print("Location updated in Firestore: ${position.latitude}, ${position.longitude}");
    } catch (e) {
      print("Error updating location: $e");
    }
  }
  
  void stopTracking() {
    _positionStreamSubscription?.cancel();
  }
}
