import 'dart:async';
import 'package:geolocator/geolocator.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:firebase_auth/firebase_auth.dart';

class LocationService {
  late final FirebaseFirestore _db;
  late final FirebaseMessaging _messaging;
  late final FirebaseAuth _auth;
  
  StreamSubscription<Position>? _positionStreamSubscription;
  String? _fcmToken;

  Future<void> startTracking() async {
    _db = FirebaseFirestore.instance;
    _messaging = FirebaseMessaging.instance;
    _auth = FirebaseAuth.instance;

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

    // Get FCM Token to identify this device for push notifications
    try {
      _fcmToken = await _messaging.getToken();
    } catch (e) {
      print("Failed to get FCM token: $e");
    }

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

  Future<void> _updateLocationInFirestore(Position position) async {
    final user = _auth.currentUser;
    if (user == null) return; // Must be logged in
    
    try {
      final data = <String, dynamic>{
        'latitude': position.latitude,
        'longitude': position.longitude,
        'email': user.email,
        'lastUpdated': FieldValue.serverTimestamp(),
      };
      
      if (_fcmToken != null) {
        data['fcmToken'] = _fcmToken;
      }
      
      await _db.collection('users').doc(user.uid).set(data, SetOptions(merge: true));
      print("Location updated in Firestore for user ${user.email}");
    } catch (e) {
      print("Error updating location: $e");
    }
  }
  
  void stopTracking() {
    _positionStreamSubscription?.cancel();
  }
}
