# hci-project
## Getting Started

This repository requires **Python 3.8 to 3.11** due to framework dependencies.

### For Mac Users:
1. Open terminal in the directory and initialize setup:
   ```bash
   ./setup.sh
   ```
2. Activate and run:
   ```bash
   source mp_env/bin/activate
   pip install -r requirements.txt
   python main.py
   ```

### For Windows Users:
1. Open Command Prompt (cmd) in the directory and initialize setup:
   ```cmd
   setup.bat
   ```
2. Activate and run:
   ```cmd
   mp_env\Scripts\activate.bat
   pip install -r requirements.txt
   python main.py
   ```

## Phase 1 safety review (experimental)

For the web application, set a private DRONE_PILOT_TOKEN (at least 16 characters) before running python server.py, and enter the same token in the dashboard. The backend binds only to loopback and allows the local Vite origin. Only one pilot session and one camera stream are permitted. Never expose this development server to a network. Space requests emergency stop; losing browser focus requests landing. The standalone application also accepts Space.

The controller uses a latest-value movement slot, separate safety requests, a latched emergency state, and a 750 ms camera/input timeout. SDK operations are serialized on the flight worker; buzzer and flip operations are temporarily disabled. Landing and emergency requests cannot interrupt an already blocked SDK call. State indicates SDK call completion, not independent confirmation of physical landing. Keep the hardware emergency control available. This code is experimental and must be tested with mocks and controlled hardware testing before flight. No flight safety guarantee is implied.
