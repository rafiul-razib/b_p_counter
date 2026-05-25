require("dotenv").config();

const cors = require("cors");
const express = require("express");

const { closeMongo, connectToMongo } = require("./config/db");
const eventRoutes = require("./routes/eventRoutes");

const app = express();
const PORT = process.env.PORT || 5000;

// Allow requests from the Python AI service and future frontend apps.
app.use(cors());

// Parse JSON request bodies.
app.use(express.json());

app.get("/", (req, res) => {
  res.send("Bus Passenger Counter Backend Running");
});

app.use("/api", eventRoutes);

async function startServer() {
  try {
    await connectToMongo();

    app.listen(PORT, () => {
      console.log(`Backend running on http://localhost:${PORT}`);
    });
  } catch (error) {
    console.error("Failed to start backend:", error.message);
    process.exit(1);
  }
}

// Close MongoDB cleanly when the dev server is stopped.
process.on("SIGINT", async () => {
  await closeMongo();
  process.exit(0);
});

startServer();
