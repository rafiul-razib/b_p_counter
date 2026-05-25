const { getDb } = require("../config/db");
const validateEvent = require("../utils/validateEvent");

const COLLECTION_NAME = "passenger_events";

function eventsCollection() {
  return getDb().collection(COLLECTION_NAME);
}

/**
 * POST /api/events
 * Save one confirmed IN/OUT passenger event.
 */
async function createEvent(req, res) {
  const { isValid, errors, event } = validateEvent(req.body);

  if (!isValid) {
    return res.status(400).json({
      success: false,
      message: "Invalid passenger event",
      errors,
    });
  }

  try {
    const result = await eventsCollection().insertOne(event);
    const savedEvent = {
      _id: result.insertedId,
      ...event,
    };

    return res.status(201).json({
      success: true,
      message: "Passenger event saved",
      event: savedEvent,
    });
  } catch (error) {
    console.error("Failed to save passenger event:", error);
    return res.status(500).json({
      success: false,
      message: "Database error while saving passenger event",
    });
  }
}

/**
 * GET /api/events
 * Return latest 50 events, newest first.
 */
async function getEvents(req, res) {
  try {
    const events = await eventsCollection()
      .find({})
      .sort({ timestamp: -1, _id: -1 })
      .limit(50)
      .toArray();

    return res.json({
      success: true,
      count: events.length,
      events,
    });
  } catch (error) {
    console.error("Failed to get events:", error);
    return res.status(500).json({
      success: false,
      message: "Database error while reading passenger events",
    });
  }
}

/**
 * GET /api/bus/:busId/live-count
 * Return the newest passenger count for one bus.
 */
async function getLiveCount(req, res) {
  const { busId } = req.params;

  try {
    const latestEvent = await eventsCollection().findOne(
      { busId },
      { sort: { timestamp: -1, _id: -1 } }
    );

    return res.json({
      success: true,
      busId,
      passengerCount: latestEvent ? latestEvent.passengerCount : 0,
      lastEvent: latestEvent || null,
    });
  } catch (error) {
    console.error("Failed to get live count:", error);
    return res.status(500).json({
      success: false,
      message: "Database error while reading live count",
    });
  }
}

/**
 * GET /api/bus/:busId/summary
 * Return current count, totals, total events, and latest event for one bus.
 */
async function getBusSummary(req, res) {
  const { busId } = req.params;

  try {
    const [latestEvent, totalEvents] = await Promise.all([
      eventsCollection().findOne(
        { busId },
        { sort: { timestamp: -1, _id: -1 } }
      ),
      eventsCollection().countDocuments({ busId }),
    ]);

    return res.json({
      success: true,
      busId,
      passengerCount: latestEvent ? latestEvent.passengerCount : 0,
      totalEntries: latestEvent ? latestEvent.totalEntries : 0,
      totalExits: latestEvent ? latestEvent.totalExits : 0,
      totalEvents,
      lastEvent: latestEvent || null,
    });
  } catch (error) {
    console.error("Failed to get bus summary:", error);
    return res.status(500).json({
      success: false,
      message: "Database error while reading bus summary",
    });
  }
}

module.exports = {
  createEvent,
  getEvents,
  getLiveCount,
  getBusSummary,
};
