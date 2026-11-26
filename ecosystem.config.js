// PM2 process definitions for Agentmark's testing deployment.
//   pm2 start ecosystem.config.js && pm2 save
//
// Two long-running web processes, both bound to 0.0.0.0 so they are reachable
// over the LAN at http://<this-host>:<port>:
//   - agentmark-dash   :8781  zero-dep run/report dashboard (stdlib http.server)
//   - agentmark-studio :8770  Voice Studio (FastAPI; needs the `[voice]` extra)
//
// `interpreter: "none"` runs the `agentmark` console script directly via its
// python shebang (installed by `pip install -e '.[voice]'`).

const AGENTMARK = "/home/shubham/.local/bin/agentmark";
const CWD = "/home/shubham/agentmark";

module.exports = {
  apps: [
    {
      name: "agentmark-dash",
      script: AGENTMARK,
      interpreter: "none",
      args: "serve --host 0.0.0.0 --port 8781 --suites examples",
      cwd: CWD,
      autorestart: true,
      max_restarts: 10,
      env: {
        PYTHONUNBUFFERED: "1",
        // Durable run-history DB (Phase 5/6 persistence layer).
        AGENTMARK_DB: "/home/shubham/.agentmark/runs.db",
      },
    },
    {
      name: "agentmark-studio",
      script: AGENTMARK,
      interpreter: "none",
      args: "voice serve --host 0.0.0.0 --port 8770",
      cwd: CWD,
      autorestart: true,
      max_restarts: 10,
      env: {
        PYTHONUNBUFFERED: "1",
        // GCP creds so on-demand TTS works (absolute — PM2 cwd may differ).
        GOOGLE_APPLICATION_CREDENTIALS:
          "/home/shubham/agentmark/service-account.json",
        GOOGLE_GENAI_USE_VERTEXAI: "true",
        GOOGLE_CLOUD_PROJECT: "your-gcp-project",
        GOOGLE_CLOUD_LOCATION: "us-central1",
      },
    },
  ],
};
