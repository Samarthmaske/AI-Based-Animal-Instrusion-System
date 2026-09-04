import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'location_service.dart';

// Background message handler for FCM
@pragma('vm:entry-point')
Future<void> _firebaseMessagingBackgroundHandler(RemoteMessage message) async {
  await Firebase.initializeApp();
  print("Handling a background message: ${message.messageId}");
}

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  
  // We initialize Firebase later after the user provides google-services.json
  // For now, this requires the native config to be present to succeed.
  try {
    await Firebase.initializeApp();
    FirebaseMessaging.onBackgroundMessage(_firebaseMessagingBackgroundHandler);
  } catch (e) {
    print("Firebase initialization failed. Make sure google-services.json is added. Error: $e");
  }
  
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Animal Alert System',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.red),
        useMaterial3: true,
      ),
      home: const AlertHomePage(),
    );
  }
}

class AlertHomePage extends StatefulWidget {
  const AlertHomePage({super.key});

  @override
  State<AlertHomePage> createState() => _AlertHomePageState();
}

class _AlertHomePageState extends State<AlertHomePage> {
  final LocationService _locationService = LocationService();
  String _status = 'Initializing...';
  List<RemoteMessage> _alerts = [];

  @override
  void initState() {
    super.initState();
    _setupFCM();
    _startLocationTracking();
  }

  void _setupFCM() async {
    try {
      FirebaseMessaging messaging = FirebaseMessaging.instance;

      NotificationSettings settings = await messaging.requestPermission(
        alert: true,
        announcement: false,
        badge: true,
        carPlay: false,
        criticalAlert: true,
        provisional: false,
        sound: true,
      );

      if (settings.authorizationStatus == AuthorizationStatus.authorized) {
        print('User granted permission');
      }

      // Handle incoming messages while the app is in the foreground
      FirebaseMessaging.onMessage.listen((RemoteMessage message) {
        print('Got a message whilst in the foreground!');
        setState(() {
          _alerts.insert(0, message);
        });
        
        // Show dialog for immediate attention
        if (message.notification != null) {
          showDialog(
            context: context,
            builder: (_) => AlertDialog(
              title: Text(message.notification!.title ?? 'Alert'),
              content: Text(message.notification!.body ?? 'You have a new alert.'),
              actions: [
                TextButton(
                  onPressed: () => Navigator.pop(context),
                  child: const Text('Dismiss'),
                ),
              ],
            )
          );
        }
      });
    } catch (e) {
      setState(() {
        _status = 'FCM Setup failed: Firebase not configured.';
      });
    }
  }

  void _startLocationTracking() async {
    setState(() {
      _status = 'Requesting location permissions...';
    });
    
    try {
      await _locationService.startTracking();
      setState(() {
        _status = 'Location tracking active. Waiting for alerts...';
      });
    } catch (e) {
      setState(() {
        _status = 'Location error: $e';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        title: const Text('Live Animal Alerts'),
      ),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Card(
              color: Colors.green.shade100,
              child: Padding(
                padding: const EdgeInsets.all(16.0),
                child: Column(
                  children: [
                    const Icon(Icons.location_on, size: 48, color: Colors.green),
                    const SizedBox(height: 8),
                    Text(
                      _status,
                      textAlign: TextAlign.center,
                      style: const TextStyle(fontSize: 16),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 24),
            const Text(
              'Recent Alerts (Within 5km)',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
            ),
            const Divider(),
            Expanded(
              child: _alerts.isEmpty
                  ? const Center(child: Text('No alerts received yet.'))
                  : ListView.builder(
                      itemCount: _alerts.length,
                      itemBuilder: (context, index) {
                        final alert = _alerts[index];
                        return Card(
                          color: Colors.red.shade50,
                          child: ListTile(
                            leading: const Icon(Icons.warning, color: Colors.red),
                            title: Text(alert.notification?.title ?? 'Alert'),
                            subtitle: Text(alert.notification?.body ?? ''),
                            trailing: Text(
                              alert.sentTime != null 
                                ? "${alert.sentTime!.hour}:${alert.sentTime!.minute.toString().padLeft(2, '0')}"
                                : ""
                            ),
                          ),
                        );
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
