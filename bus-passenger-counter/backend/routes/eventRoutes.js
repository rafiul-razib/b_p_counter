const express = require("express");
const {
  createEvent,
  getBusSummary,
  getEvents,
  getLiveCount,
} = require("../controllers/eventController");

const router = express.Router();

// Save one confirmed IN/OUT crossing event.
router.post("/events", createEvent);

// Read latest 50 passenger events.
router.get("/events", getEvents);

// Read the latest passenger count for one bus.
router.get("/bus/:busId/live-count", getLiveCount);

// Read count totals and the latest event for one bus.
router.get("/bus/:busId/summary", getBusSummary);

module.exports = router;
