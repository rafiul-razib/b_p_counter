const { MongoClient } = require("mongodb");

let client;
let db;

/**
 * Connect to MongoDB once and reuse the same connection everywhere.
 * This uses the native mongodb package (no Mongoose).
 */
async function connectToMongo() {
  if (db) {
    return db;
  }

  const mongoUri = process.env.MONGO_URI;
  const dbName = process.env.DB_NAME || "bus_counter";

  if (!mongoUri) {
    throw new Error("MONGO_URI is required. Add it to your .env file.");
  }

  client = new MongoClient(mongoUri);
  await client.connect();

  db = client.db(dbName);

  // Helpful indexes for latest-event queries and bus summaries.
  const events = db.collection("passenger_events");
  await events.createIndex({ busId: 1, timestamp: -1 });
  await events.createIndex({ timestamp: -1 });

  console.log(`MongoDB connected: ${dbName}`);
  return db;
}

function getDb() {
  if (!db) {
    throw new Error("Database not connected. Call connectToMongo() first.");
  }
  return db;
}

async function closeMongo() {
  if (client) {
    await client.close();
    client = undefined;
    db = undefined;
  }
}

module.exports = {
  connectToMongo,
  getDb,
  closeMongo,
};
