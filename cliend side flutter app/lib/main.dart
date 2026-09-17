import 'dart:async';
import 'package:flutter/material.dart';
import 'package:firebase_core/firebase_core.dart';
import 'package:firebase_messaging/firebase_messaging.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:cloud_firestore/cloud_firestore.dart';
import 'location_service.dart';
import 'login_page.dart';

import 'firebase_options.dart';

// Background message handler for FCM
@pragma('vm:entry-point')
Future<void> _firebaseMessagingBackgroundHandler(RemoteMessage message) async {
  await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
  print("Handling a background message: ${message.messageId}");
}

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  
  try {
    await Firebase.initializeApp(options: DefaultFirebaseOptions.currentPlatform);
    FirebaseMessaging.onBackgroundMessage(_firebaseMessagingBackgroundHandler);
  } catch (e) {
    print("Firebase initialization failed. Error: $e");
  }
  
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Wildlife Alerts',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.red.shade900,
          primary: Colors.red.shade700,
          secondary: Colors.redAccent,
        ),
        useMaterial3: true,
        appBarTheme: AppBarTheme(
          centerTitle: true,
          backgroundColor: Colors.red.shade900,
          foregroundColor: Colors.white,
          elevation: 0,
        ),
      ),
      home: const AuthGate(),
    );
  }
}

class AuthGate extends StatelessWidget {
  const AuthGate({super.key});

  @override
  Widget build(BuildContext context) {
    return StreamBuilder<User?>(
      stream: FirebaseAuth.instance.authStateChanges(),
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting) {
          return const Scaffold(
            body: Center(child: CircularProgressIndicator()),
          );
        }
        
        // If logged in, go to home page
        if (snapshot.hasData) {
          return const AlertHomePage();
        }
        
        // Otherwise, show login page
        return const LoginPage();
      },
    );
  }
}

class AlertHomePage extends StatefulWidget {
  const AlertHomePage({super.key});

  @override
  State<AlertHomePage> createState() => _AlertHomePageState();
}

class _AlertHomePageState extends State<AlertHomePage> with SingleTickerProviderStateMixin {
  final GlobalKey<ScaffoldState> _scaffoldKey = GlobalKey<ScaffoldState>();
  final LocationService _locationService = LocationService();
  String _status = 'Initializing...';
  final GlobalKey<AnimatedListState> _listKey = GlobalKey<AnimatedListState>();
  final List<Map<String, dynamic>> _alerts = [];
  late AnimationController _pulseController;
  bool _isTracking = false;
  int _unreadAlertCount = 0;
  StreamSubscription<QuerySnapshot>? _firestoreSubscription;

  @override
  void initState() {
    super.initState();
    _pulseController = AnimationController(
      vsync: this,
      duration: const Duration(seconds: 2),
    )..repeat(reverse: true);
    
    _setupFCM();
    _setupFirestoreNotifications();
    _startLocationTracking();
  }
  
  @override
  void dispose() {
    _firestoreSubscription?.cancel();
    _pulseController.dispose();
    _locationService.stopTracking();
    super.dispose();
  }

  String _formatAlertTime(dynamic timeVal) {
    DateTime? dt;
    if (timeVal is Timestamp) {
      dt = timeVal.toDate();
    } else if (timeVal is DateTime) {
      dt = timeVal;
    }
    if (dt == null) return '';
    final now = DateTime.now();
    final diff = now.difference(dt);
    if (diff.inSeconds < 60) return "Just now";
    if (diff.inMinutes < 60) return "${diff.inMinutes}m ago";
    if (diff.inHours < 24 && dt.day == now.day) {
      final hour = dt.hour % 12 == 0 ? 12 : dt.hour % 12;
      final ampm = dt.hour >= 12 ? 'PM' : 'AM';
      final minute = dt.minute.toString().padLeft(2, '0');
      return "Today at $hour:$minute $ampm";
    }
    final hour = dt.hour % 12 == 0 ? 12 : dt.hour % 12;
    final ampm = dt.hour >= 12 ? 'PM' : 'AM';
    final minute = dt.minute.toString().padLeft(2, '0');
    return "${dt.day}/${dt.month}/${dt.year} $hour:$minute $ampm";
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
        print('User granted notification permission');
      }

      // Handle incoming messages while the app is in the foreground
      FirebaseMessaging.onMessage.listen((RemoteMessage message) {
        print('Got FCM message whilst in foreground: ${message.notification?.title}');
        
        final alertTitle = message.notification?.title ?? '⚠️ High Alert';
        final alertBody = message.notification?.body ?? 'Intrusion alert detected.';
        final alertData = {
          'title': alertTitle,
          'body': alertBody,
          'time': message.sentTime ?? DateTime.now(),
          'read': false,
          'risk_level': 'HIGH',
        };
        
        _alerts.insert(0, alertData);
        _listKey.currentState?.insertItem(0, duration: const Duration(milliseconds: 500));
        
        if (mounted) {
          setState(() {
            _unreadAlertCount++;
          });
        }
        
        // Show emergency dialog with shortcut to notification sidebar
        _showHighAlertDialog(alertTitle, alertBody, null);
      });
    } catch (e) {
      setState(() {
        _status = 'FCM Setup failed: $e';
      });
    }
  }

  void _setupFirestoreNotifications() {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return;
    
    _firestoreSubscription?.cancel();
    _firestoreSubscription = FirebaseFirestore.instance
        .collection('users')
        .doc(user.uid)
        .collection('notifications')
        .orderBy('timestamp', descending: true)
        .snapshots()
        .listen((snapshot) {
      for (var change in snapshot.docChanges) {
        if (change.type == DocumentChangeType.added) {
          final data = change.doc.data();
          if (data != null && data['read'] == false) {
            final alertTitle = data['title'] ?? '⚠️ High Alert';
            final alertBody = data['body'] ?? 'Emergency intrusion alert triggered.';
            final timestamp = data['timestamp'] as Timestamp?;
            
            final alertData = {
              'id': change.doc.id,
              'title': alertTitle,
              'body': alertBody,
              'time': timestamp?.toDate() ?? DateTime.now(),
              'read': false,
              'risk_level': data['risk_level'] ?? 'HIGH',
            };
            
            if (!_alerts.any((a) => a['id'] == change.doc.id)) {
              _alerts.insert(0, alertData);
              _listKey.currentState?.insertItem(0, duration: const Duration(milliseconds: 500));
            }
            
            // Pop alert dialog that connects to sidebar
            _showHighAlertDialog(alertTitle, alertBody, change.doc.reference);
          }
        }
      }

      final unread = snapshot.docs.where((d) {
        final data = d.data();
        return data['read'] == false;
      }).length;

      if (mounted) {
        setState(() {
          _unreadAlertCount = unread;
        });
      }
    }, onError: (err) {
      print('Firestore notifications listener error: $err');
    });
  }

  void _showHighAlertDialog(String title, String body, DocumentReference? docRef) {
    if (!mounted) return;

    showDialog(
      context: context,
      builder: (dialogCtx) => AlertDialog(
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        backgroundColor: Colors.white,
        titlePadding: const EdgeInsets.fromLTRB(20, 20, 20, 10),
        contentPadding: const EdgeInsets.symmetric(horizontal: 20, vertical: 10),
        title: Row(
          children: [
            Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: Colors.red.shade50,
                shape: BoxShape.circle,
                border: Border.all(color: Colors.red.shade200),
              ),
              child: const Icon(Icons.warning_rounded, color: Colors.red, size: 30),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Container(
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                    decoration: BoxDecoration(
                      color: Colors.red.shade700,
                      borderRadius: BorderRadius.circular(6),
                    ),
                    child: const Text(
                      '🚨 HIGH ALERT TRIGGERED',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 10,
                        fontWeight: FontWeight.w900,
                        letterSpacing: 0.5,
                      ),
                    ),
                  ),
                  const SizedBox(height: 6),
                  Text(
                    title,
                    style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 16, color: Colors.black87),
                  ),
                ],
              ),
            ),
          ],
        ),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(body, style: TextStyle(fontSize: 14, color: Colors.grey.shade800, height: 1.4)),
            const SizedBox(height: 12),
            Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: Colors.red.shade50,
                borderRadius: BorderRadius.circular(10),
                border: Border.all(color: Colors.red.shade100),
              ),
              child: const Row(
                children: [
                  Icon(Icons.info_outline, color: Colors.red, size: 18),
                  SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      'This alert is now logged in your Notification Sidebar.',
                      style: TextStyle(fontSize: 12, color: Colors.red, fontWeight: FontWeight.w500),
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
        actionsPadding: const EdgeInsets.fromLTRB(16, 10, 16, 16),
        actions: [
          TextButton(
            onPressed: () {
              Navigator.pop(dialogCtx);
              docRef?.update({'read': true});
            },
            child: const Text('Dismiss', style: TextStyle(color: Colors.grey)),
          ),
          ElevatedButton.icon(
            onPressed: () {
              Navigator.pop(dialogCtx);
              docRef?.update({'read': true});
              // Open the Notification Sidebar!
              _scaffoldKey.currentState?.openEndDrawer();
            },
            style: ElevatedButton.styleFrom(
              backgroundColor: Colors.red.shade700,
              foregroundColor: Colors.white,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
            ),
            icon: const Icon(Icons.notifications_active, size: 18),
            label: const Text('Open Notification Sidebar', style: TextStyle(fontWeight: FontWeight.bold)),
          ),
        ],
      ),
    );
  }

  Future<void> _simulateHighAlert() async {
    final user = FirebaseAuth.instance.currentUser;
    const alertTitle = '⚠️ High Alert: Tiger Detected Nearby!';
    const alertBody = 'A high-risk Tiger was detected near Camera_01 (0.8 km away). High alert triggered!';
    final now = DateTime.now();

    if (user != null) {
      try {
        await FirebaseFirestore.instance
            .collection('users')
            .doc(user.uid)
            .collection('notifications')
            .add({
          'title': alertTitle,
          'body': alertBody,
          'timestamp': FieldValue.serverTimestamp(),
          'read': false,
          'risk_level': 'HIGH',
        });
        return;
      } catch (e) {
        print('Firestore add failed: $e');
      }
    }

    // Local fallback if offline or no Firestore connection
    final alertData = {
      'id': DateTime.now().millisecondsSinceEpoch.toString(),
      'title': alertTitle,
      'body': alertBody,
      'time': now,
      'read': false,
      'risk_level': 'HIGH',
    };
    setState(() {
      _alerts.insert(0, alertData);
      _unreadAlertCount++;
    });
    _listKey.currentState?.insertItem(0, duration: const Duration(milliseconds: 500));
    _showHighAlertDialog(alertTitle, alertBody, null);
  }

  Future<void> _markAllNotificationsAsRead() async {
    final user = FirebaseAuth.instance.currentUser;
    if (user != null) {
      try {
        final query = await FirebaseFirestore.instance
            .collection('users')
            .doc(user.uid)
            .collection('notifications')
            .where('read', isEqualTo: false)
            .get();
        final batch = FirebaseFirestore.instance.batch();
        for (var doc in query.docs) {
          batch.update(doc.reference, {'read': true});
        }
        await batch.commit();
      } catch (e) {
        print('Error marking all as read: $e');
      }
    }

    setState(() {
      for (var a in _alerts) {
        a['read'] = true;
      }
      _unreadAlertCount = 0;
    });
  }

  Future<void> _clearAllNotifications() async {
    final user = FirebaseAuth.instance.currentUser;
    if (user != null) {
      try {
        final query = await FirebaseFirestore.instance
            .collection('users')
            .doc(user.uid)
            .collection('notifications')
            .get();
        final batch = FirebaseFirestore.instance.batch();
        for (var doc in query.docs) {
          batch.delete(doc.reference);
        }
        await batch.commit();
      } catch (e) {
        print('Error clearing notifications: $e');
      }
    }

    setState(() {
      _alerts.clear();
      _unreadAlertCount = 0;
    });
  }

  void _startLocationTracking() async {
    setState(() {
      _status = 'Requesting location...';
      _isTracking = false;
    });
    
    try {
      await _locationService.startTracking();
      setState(() {
        _status = 'Tracking Active. Waiting for alerts...';
        _isTracking = true;
      });
    } catch (e) {
      setState(() {
        _status = 'Location error: $e';
        _isTracking = false;
      });
    }
  }
  
  Future<void> _logout() async {
    _locationService.stopTracking();
    await FirebaseAuth.instance.signOut();
  }

  Future<void> _showEditProfileDialog() async {
    final user = FirebaseAuth.instance.currentUser;
    if (user == null) return;
    
    final phoneController = TextEditingController();
    
    // Show loading
    showDialog(
      context: context,
      barrierDismissible: false,
      builder: (context) => const Center(child: CircularProgressIndicator())
    );
    
    try {
      final doc = await FirebaseFirestore.instance.collection('users').doc(user.uid).get();
      if (doc.exists && doc.data() != null) {
        phoneController.text = doc.data()!['phone'] ?? '';
      }
    } catch (e) {
      print(e);
    }
    
    if (!mounted) return;
    Navigator.pop(context); // pop loading
    
    showDialog(
      context: context,
      builder: (context) {
        bool isSaving = false;
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              title: const Text('Edit Profile'),
              content: isSaving 
                ? const SizedBox(height: 100, child: Center(child: CircularProgressIndicator()))
                : TextField(
                    controller: phoneController,
                    decoration: InputDecoration(
                      labelText: 'Phone Number',
                      prefixIcon: const Icon(Icons.phone),
                      border: OutlineInputBorder(borderRadius: BorderRadius.circular(12)),
                    ),
                    keyboardType: TextInputType.phone,
                  ),
              actions: [
                TextButton(
                  onPressed: isSaving ? null : () => Navigator.pop(context),
                  child: const Text('Cancel', style: TextStyle(color: Colors.grey)),
                ),
                ElevatedButton(
                  style: ElevatedButton.styleFrom(
                    backgroundColor: Colors.red.shade700,
                    foregroundColor: Colors.white,
                  ),
                  onPressed: isSaving ? null : () async {
                    setDialogState(() { isSaving = true; });
                    await FirebaseFirestore.instance.collection('users').doc(user.uid).set({
                      'phone': phoneController.text.trim(),
                    }, SetOptions(merge: true));
                    if (context.mounted) Navigator.pop(context);
                  },
                  child: const Text('Save'),
                ),
              ],
            );
          }
        );
      }
    );
  }

  Widget _buildAlertItem(BuildContext context, int index, Animation<double> animation) {
    final alert = _alerts[index];
    final timeStr = _formatAlertTime(alert['time']);
        
    return SlideTransition(
      position: animation.drive(Tween(begin: const Offset(1, 0), end: const Offset(0, 0)).chain(CurveTween(curve: Curves.easeOutCubic))),
      child: FadeTransition(
        opacity: animation,
        child: Card(
          margin: const EdgeInsets.only(bottom: 12),
          elevation: 4,
          shadowColor: Colors.red.withAlpha(50),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: BorderSide(color: Colors.red.shade100, width: 1)
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 8.0),
            child: ListTile(
              leading: Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: Colors.red.shade50,
                  shape: BoxShape.circle,
                ),
                child: const Icon(Icons.pets, color: Colors.red),
              ),
              title: Text(
                alert['title'] ?? 'Alert',
                style: const TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
              ),
              subtitle: Padding(
                padding: const EdgeInsets.only(top: 4.0),
                child: Text(alert['body'] ?? '', style: TextStyle(color: Colors.grey.shade700)),
              ),
              trailing: Text(
                timeStr,
                style: const TextStyle(fontWeight: FontWeight.w500, color: Colors.grey),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildSidebarNotificationCard(Map<String, dynamic> data, DocumentReference? docRef) {
    final bool isUnread = data['read'] == false;
    final String title = data['title'] ?? '⚠️ High Alert';
    final String body = data['body'] ?? 'Intrusion alert detected.';
    final String riskLevel = (data['risk_level'] ?? 'HIGH').toString().toUpperCase();
    final timeStr = _formatAlertTime(data['timestamp'] ?? data['time']);

    return Card(
      elevation: isUnread ? 3 : 1,
      margin: EdgeInsets.zero,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(14),
        side: BorderSide(
          color: isUnread ? Colors.red.shade400 : Colors.grey.shade300,
          width: isUnread ? 1.5 : 1.0,
        ),
      ),
      color: isUnread ? Colors.red.shade50.withAlpha(120) : Colors.white,
      child: Padding(
        padding: const EdgeInsets.all(12.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: isUnread ? Colors.red.shade100 : Colors.grey.shade100,
                    shape: BoxShape.circle,
                  ),
                  child: Icon(
                    Icons.warning_amber_rounded,
                    color: isUnread ? Colors.red.shade700 : Colors.grey.shade700,
                    size: 22,
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: [
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                            decoration: BoxDecoration(
                              color: Colors.red.shade700,
                              borderRadius: BorderRadius.circular(4),
                            ),
                            child: Text(
                              '$riskLevel ALERT',
                              style: const TextStyle(color: Colors.white, fontSize: 9, fontWeight: FontWeight.w900),
                            ),
                          ),
                          if (isUnread)
                            Container(
                              width: 8,
                              height: 8,
                              decoration: const BoxDecoration(
                                color: Colors.red,
                                shape: BoxShape.circle,
                              ),
                            ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      Text(
                        title,
                        style: TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                          color: isUnread ? Colors.red.shade900 : Colors.black87,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              body,
              style: TextStyle(fontSize: 13, color: Colors.grey.shade800, height: 1.3),
            ),
            const SizedBox(height: 10),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(
                  timeStr,
                  style: TextStyle(fontSize: 11, color: Colors.grey.shade600, fontWeight: FontWeight.w500),
                ),
                if (isUnread && docRef != null)
                  InkWell(
                    onTap: () => docRef.update({'read': true}),
                    borderRadius: BorderRadius.circular(4),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                      child: Row(
                        children: [
                          Icon(Icons.check, size: 14, color: Colors.red.shade700),
                          const SizedBox(width: 4),
                          Text(
                            'Acknowledge',
                            style: TextStyle(fontSize: 11, color: Colors.red.shade700, fontWeight: FontWeight.bold),
                          ),
                        ],
                      ),
                    ),
                  )
                else if (docRef != null)
                  InkWell(
                    onTap: () => docRef.delete(),
                    borderRadius: BorderRadius.circular(4),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                      child: Text(
                        'Remove',
                        style: TextStyle(fontSize: 11, color: Colors.grey.shade500),
                      ),
                    ),
                  ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildEmptySidebar() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(28.0),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Container(
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: Colors.green.shade50,
                shape: BoxShape.circle,
              ),
              child: Icon(Icons.shield_outlined, size: 56, color: Colors.green.shade600),
            ),
            const SizedBox(height: 16),
            const Text(
              'No Active High Alerts',
              style: TextStyle(fontSize: 17, fontWeight: FontWeight.bold, color: Colors.black87),
            ),
            const SizedBox(height: 8),
            Text(
              'When dangerous animals (e.g. Tiger, Leopard) are detected near your geofenced perimeter, trigger messages will appear here immediately.',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 12, color: Colors.grey.shade600, height: 1.4),
            ),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              onPressed: _simulateHighAlert,
              style: ElevatedButton.styleFrom(
                backgroundColor: Colors.red.shade700,
                foregroundColor: Colors.white,
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
              ),
              icon: const Icon(Icons.bolt, size: 16),
              label: const Text('Simulate High Alert Trigger'),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildLocalSidebarList() {
    if (_alerts.isEmpty) {
      return _buildEmptySidebar();
    }
    return ListView.separated(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      itemCount: _alerts.length,
      separatorBuilder: (_, __) => const SizedBox(height: 10),
      itemBuilder: (context, index) {
        final alert = _alerts[index];
        return _buildSidebarNotificationCard(alert, null);
      },
    );
  }

  Widget _buildNotificationSidebar(BuildContext context) {
    final user = FirebaseAuth.instance.currentUser;
    final drawerWidth = MediaQuery.of(context).size.width > 600 ? 420.0 : MediaQuery.of(context).size.width * 0.88;

    return Drawer(
      width: drawerWidth,
      backgroundColor: Colors.white,
      child: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Header
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 18),
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  colors: [Colors.red.shade900, Colors.red.shade700],
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                ),
                boxShadow: [
                  BoxShadow(
                    color: Colors.black.withAlpha(50),
                    blurRadius: 8,
                    offset: const Offset(0, 3),
                  ),
                ],
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Row(
                        children: [
                          Container(
                            padding: const EdgeInsets.all(8),
                            decoration: BoxDecoration(
                              color: Colors.white.withAlpha(50),
                              borderRadius: BorderRadius.circular(10),
                            ),
                            child: const Icon(Icons.crisis_alert_rounded, color: Colors.white, size: 24),
                          ),
                          const SizedBox(width: 12),
                          const Text(
                            'Alert Notifications',
                            style: TextStyle(
                              color: Colors.white,
                              fontSize: 19,
                              fontWeight: FontWeight.bold,
                              letterSpacing: 0.3,
                            ),
                          ),
                        ],
                      ),
                      IconButton(
                        icon: const Icon(Icons.close, color: Colors.white),
                        tooltip: 'Close Sidebar',
                        onPressed: () => Navigator.of(context).pop(),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12),
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Container(
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                        decoration: BoxDecoration(
                          color: Colors.black.withAlpha(60),
                          borderRadius: BorderRadius.circular(20),
                        ),
                        child: const Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(Icons.circle, color: Colors.greenAccent, size: 8),
                            SizedBox(width: 6),
                            Text(
                              'REAL-TIME INTRUSION FEED',
                              style: TextStyle(color: Colors.white, fontSize: 10, fontWeight: FontWeight.bold, letterSpacing: 0.5),
                            ),
                          ],
                        ),
                      ),
                      TextButton.icon(
                        onPressed: _simulateHighAlert,
                        icon: const Icon(Icons.bolt, color: Colors.amberAccent, size: 16),
                        label: const Text('Test Trigger', style: TextStyle(color: Colors.amberAccent, fontSize: 11, fontWeight: FontWeight.bold)),
                        style: TextButton.styleFrom(
                          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                          backgroundColor: Colors.white.withAlpha(40),
                          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),

            // Controls sub-bar
            Container(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
              color: Colors.grey.shade100,
              child: Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Row(
                    children: [
                      Text(
                        'HIGH ALERTS',
                        style: TextStyle(
                          fontSize: 12,
                          fontWeight: FontWeight.bold,
                          color: Colors.grey.shade700,
                          letterSpacing: 0.5,
                        ),
                      ),
                      if (_unreadAlertCount > 0) ...[
                        const SizedBox(width: 8),
                        Container(
                          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                          decoration: BoxDecoration(
                            color: Colors.red.shade700,
                            borderRadius: BorderRadius.circular(10),
                          ),
                          child: Text(
                            '$_unreadAlertCount New',
                            style: const TextStyle(color: Colors.white, fontSize: 11, fontWeight: FontWeight.bold),
                          ),
                        ),
                      ],
                    ],
                  ),
                  Row(
                    children: [
                      TextButton(
                        onPressed: _markAllNotificationsAsRead,
                        style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
                        child: const Text('Mark all read', style: TextStyle(fontSize: 12)),
                      ),
                      IconButton(
                        icon: Icon(Icons.delete_sweep_outlined, size: 20, color: Colors.grey.shade600),
                        tooltip: 'Clear All',
                        visualDensity: VisualDensity.compact,
                        onPressed: _clearAllNotifications,
                      ),
                    ],
                  ),
                ],
              ),
            ),

            // Notification List
            Expanded(
              child: user == null
                  ? _buildLocalSidebarList()
                  : StreamBuilder<QuerySnapshot>(
                      stream: FirebaseFirestore.instance
                          .collection('users')
                          .doc(user.uid)
                          .collection('notifications')
                          .orderBy('timestamp', descending: true)
                          .snapshots(),
                      builder: (context, snapshot) {
                        if (snapshot.connectionState == ConnectionState.waiting && !snapshot.hasData) {
                          return const Center(child: CircularProgressIndicator());
                        }

                        final docs = snapshot.data?.docs ?? [];
                        if (docs.isEmpty) {
                          return _buildEmptySidebar();
                        }

                        return ListView.separated(
                          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
                          itemCount: docs.length,
                          separatorBuilder: (_, __) => const SizedBox(height: 10),
                          itemBuilder: (context, index) {
                            final doc = docs[index];
                            final data = doc.data() as Map<String, dynamic>;
                            return _buildSidebarNotificationCard(data, doc.reference);
                          },
                        );
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      key: _scaffoldKey,
      backgroundColor: Colors.grey.shade50,
      endDrawer: _buildNotificationSidebar(context),
      appBar: AppBar(
        title: const Text('Live Animal Alerts'),
        actions: [
          // Notification Bell with badge to open Notification Sidebar
          Stack(
            alignment: Alignment.center,
            children: [
              IconButton(
                icon: const Icon(Icons.notifications_active_outlined),
                tooltip: 'Notification Sidebar',
                onPressed: () {
                  _scaffoldKey.currentState?.openEndDrawer();
                },
              ),
              if (_unreadAlertCount > 0)
                Positioned(
                  right: 8,
                  top: 8,
                  child: Container(
                    padding: const EdgeInsets.all(4),
                    decoration: const BoxDecoration(
                      color: Colors.amber,
                      shape: BoxShape.circle,
                    ),
                    constraints: const BoxConstraints(minWidth: 16, minHeight: 16),
                    child: Text(
                      '$_unreadAlertCount',
                      style: const TextStyle(
                        color: Colors.black87,
                        fontSize: 10,
                        fontWeight: FontWeight.bold,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ),
                ),
            ],
          ),
          IconButton(
            icon: const Icon(Icons.edit),
            tooltip: 'Edit Profile',
            onPressed: _showEditProfileDialog,
          ),
          IconButton(
            icon: const Icon(Icons.logout),
            tooltip: 'Logout',
            onPressed: _logout,
          )
        ],
      ),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            // Status Card
            Card(
              elevation: 6,
              shadowColor: Colors.black12,
              shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
              child: Container(
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(20),
                  gradient: LinearGradient(
                    colors: _isTracking 
                        ? [Colors.white, Colors.green.shade50] 
                        : [Colors.white, Colors.grey.shade100],
                    begin: Alignment.topLeft,
                    end: Alignment.bottomRight,
                  ),
                ),
                padding: const EdgeInsets.all(24.0),
                child: Column(
                  children: [
                    if (_isTracking)
                      AnimatedBuilder(
                        animation: _pulseController,
                        builder: (context, child) {
                          return Transform.scale(
                            scale: 1.0 + (_pulseController.value * 0.1),
                            child: Icon(Icons.my_location, size: 56, color: Colors.green.shade600),
                          );
                        },
                      )
                    else
                      Icon(Icons.location_disabled, size: 56, color: Colors.grey.shade400),
                    
                    const SizedBox(height: 16),
                    Text(
                      _status,
                      textAlign: TextAlign.center,
                      style: TextStyle(
                        fontSize: 16, 
                        fontWeight: FontWeight.w600,
                        color: _isTracking ? Colors.green.shade800 : Colors.grey.shade600,
                      ),
                    ),
                    const SizedBox(height: 12),
                    // Quick Action Buttons on Home
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      alignment: WrapAlignment.center,
                      children: [
                        OutlinedButton.icon(
                          onPressed: () {
                            _scaffoldKey.currentState?.openEndDrawer();
                          },
                          icon: const Icon(Icons.notifications, size: 16),
                          label: Text(
                            _unreadAlertCount > 0 ? 'Sidebar ($_unreadAlertCount Unread)' : 'Open Sidebar',
                            style: const TextStyle(fontWeight: FontWeight.bold),
                          ),
                          style: OutlinedButton.styleFrom(
                            foregroundColor: Colors.red.shade700,
                            side: BorderSide(color: Colors.red.shade300),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                        ElevatedButton.icon(
                          onPressed: _simulateHighAlert,
                          icon: const Icon(Icons.bolt, size: 16),
                          label: const Text('Simulate High Alert Trigger', style: TextStyle(fontWeight: FontWeight.bold)),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: Colors.red.shade700,
                            foregroundColor: Colors.white,
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 28),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Padding(
                  padding: EdgeInsets.only(left: 4.0),
                  child: Text(
                    'Recent Alerts (Within 5km)',
                    style: TextStyle(fontSize: 18, fontWeight: FontWeight.w800, color: Colors.black87),
                  ),
                ),
                TextButton.icon(
                  onPressed: () {
                    _scaffoldKey.currentState?.openEndDrawer();
                  },
                  icon: const Icon(Icons.view_sidebar, size: 16),
                  label: const Text('View Sidebar', style: TextStyle(fontSize: 13, fontWeight: FontWeight.bold)),
                ),
              ],
            ),
            const SizedBox(height: 12),
            
            // Alert List
            Expanded(
              child: _alerts.isEmpty
                  ? Center(
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(Icons.check_circle_outline, size: 80, color: Colors.green.shade200),
                          const SizedBox(height: 16),
                          const Text(
                            'All Clear!',
                            style: TextStyle(fontSize: 24, fontWeight: FontWeight.bold, color: Colors.black54),
                          ),
                          const SizedBox(height: 8),
                          const Text(
                            'No animal intrusions detected nearby.',
                            style: TextStyle(color: Colors.grey),
                          )
                        ],
                      ),
                    )
                  : AnimatedList(
                      key: _listKey,
                      initialItemCount: _alerts.length,
                      itemBuilder: (context, index, animation) {
                        return _buildAlertItem(context, index, animation);
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
