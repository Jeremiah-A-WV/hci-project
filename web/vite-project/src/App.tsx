import React, { useEffect, useRef, useState } from 'react';
import './App.css';

interface Telemetry {
  status: string;
  roll: number;
  throttle: number;
  pitch: number;
  yaw: number;
  battery: number;
  shield_active: boolean;
}

function App() {
  const [telemetry, setTelemetry] = useState<Telemetry>({
    status: 'Disconnected',
    roll: 0,
    throttle: 0,
    pitch: 0,
    yaw: 0,
    battery: 0,
    shield_active: false,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const keysPressedRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws/telemetry');
    wsRef.current = ws;

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setTelemetry((prev) => ({ ...prev, ...data }));
    };

    ws.onclose = () => {
      setTelemetry((prev) => ({ ...prev, status: 'Backend Offline', shield_active: false }));
    };

    const sendCommand = (payload: Record<string, unknown>) => {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify(payload));
      }
    };

    const syncSteering = () => {
      const keys = keysPressedRef.current;
      const pitch = (keys.has('KeyW') ? 10 : 0) + (keys.has('KeyS') ? -10 : 0);
      const yaw = (keys.has('KeyD') ? 10 : 0) + (keys.has('KeyA') ? -10 : 0);
      sendCommand({ command: 'steer', pitch, yaw });
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.repeat) return;

      if (e.code === 'Space') {
        e.preventDefault();
        keysPressedRef.current.clear();
        sendCommand({ command: 'emergency_stop' });
        return;
      }
      if (e.code === 'KeyT') {
        e.preventDefault();
        sendCommand({ command: 'takeoff' });
        return;
      }
      if (e.code === 'KeyL') {
        e.preventDefault();
        keysPressedRef.current.clear();
        sendCommand({ command: 'land' });
        return;
      }
      if (e.code === 'KeyF') {
        e.preventDefault();
        sendCommand({ command: 'flip' });
        return;
      }

      if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) {
        keysPressedRef.current.add(e.code);
        syncSteering();
      }
    };

    const handleKeyUp = (e: KeyboardEvent) => {
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) {
        keysPressedRef.current.delete(e.code);
        syncSteering();
      }
    };

    // zero out steering if the browser window loses focus mid-flight
    const handleBlur = () => {
      if (keysPressedRef.current.size > 0) {
        keysPressedRef.current.clear();
        syncSteering();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    window.addEventListener('blur', handleBlur);

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      window.removeEventListener('blur', handleBlur);
      ws.close();
    };
  }, []);

  const statusColor =
    telemetry.status === 'EMERGENCY'
      ? '#f44336'
      : telemetry.status === 'NAVIGATING' || telemetry.status === 'HOVERING'
        ? '#4caf50'
        : '#ff9800';

  return (
    <div
      className="dashboard-container"
      style={{
        display: 'flex',
        gap: '2rem',
        padding: '2rem',
        fontFamily: 'sans-serif',
        backgroundColor: '#1e1e1e',
        color: 'white',
        minHeight: '100vh',
      }}
    >
      {/* Video Feed Section */}
      <div className="video-section" style={{ flex: 2 }}>
        <h2>CoDrone EDU Vision Feed</h2>
        <div style={{ border: '2px solid #333', borderRadius: '8px', overflow: 'hidden', position: 'relative' }}>
          {telemetry.status === 'EMERGENCY' && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                backgroundColor: 'rgba(255, 0, 0, 0.35)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: 'white',
                fontSize: '3rem',
                fontWeight: 'bold',
              }}
            >
              MOTORS KILLED
            </div>
          )}

          {telemetry.shield_active && telemetry.status !== 'EMERGENCY' && (
            <div
              style={{
                position: 'absolute',
                top: '20px',
                left: '50%',
                transform: 'translateX(-50%)',
                backgroundColor: 'rgba(255, 152, 0, 0.9)',
                padding: '10px 20px',
                borderRadius: '8px',
                color: 'white',
                fontSize: '1.3rem',
                fontWeight: 'bold',
              }}
            >
              SHIELD ACTIVE
            </div>
          )}

          <img
            src="http://localhost:8000/video_feed"
            alt="Live Camera Feed"
            style={{ width: '100%', height: 'auto', display: 'block' }}
          />
        </div>

        <p style={{ marginTop: '0.75rem', color: '#aaa', fontSize: '0.9rem' }}>
          <strong>Gestures:</strong> Open Palm = Takeoff | Point Index = Steer (Roll/Throttle) | Peace = Land
          <br />
          <strong>Keyboard:</strong> T = Takeoff | L = Land | WASD = Pitch/Yaw | F = Flip | Space = Emergency Stop
        </p>
      </div>

      {/* Telemetry Panel */}
      <div className="telemetry-section" style={{ flex: 1, backgroundColor: '#2a2a2a', padding: '1.5rem', borderRadius: '8px' }}>
        <h2>Live Telemetry</h2>

        <div style={{ marginBottom: '1.5rem' }}>
          <h3 style={{ color: statusColor, marginBottom: '0.5rem' }}>
            Status: {telemetry.status}
          </h3>
          <p style={{ margin: 0, color: telemetry.battery < 25 ? '#f44336' : '#ccc' }}>
            <strong>Battery:</strong> {telemetry.battery}%
          </p>
        </div>

        <div style={{ marginBottom: '1rem' }}>
          <p><strong>PID Roll Power:</strong> {telemetry.roll}</p>
          <progress value={telemetry.roll + 100} max="200" style={{ width: '100%' }} />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: '#888' }}>
            <span>-100 (Left)</span>
            <span>0</span>
            <span>+100 (Right)</span>
          </div>
        </div>

        <div style={{ marginBottom: '1rem' }}>
          <p><strong>PID Throttle Power:</strong> {telemetry.throttle}</p>
          <progress value={telemetry.throttle + 100} max="200" style={{ width: '100%' }} />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', color: '#888' }}>
            <span>-100 (Down)</span>
            <span>0</span>
            <span>+100 (Up)</span>
          </div>
        </div>

        <div style={{ marginBottom: '1rem' }}>
          <p><strong>Keyboard Pitch:</strong> {telemetry.pitch} | <strong>Yaw:</strong> {telemetry.yaw}</p>
        </div>
      </div>
    </div>
  );
}

export default App;