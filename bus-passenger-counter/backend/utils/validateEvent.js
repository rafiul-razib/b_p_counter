/**
 * Validate and normalize passenger event data before saving it.
 */
function validateEvent(body) {
  const errors = [];

  const busId = typeof body.busId === "string" ? body.busId.trim() : "";
  const eventType = typeof body.eventType === "string" ? body.eventType.trim().toUpperCase() : "";

  const passengerCount = Number(body.passengerCount);
  const totalEntries = Number(body.totalEntries);
  const totalExits = Number(body.totalExits);

  if (!busId) {
    errors.push("busId is required");
  }

  if (!["IN", "OUT"].includes(eventType)) {
    errors.push('eventType must be either "IN" or "OUT"');
  }

  if (!Number.isFinite(passengerCount)) {
    errors.push("passengerCount must be a number");
  }

  if (!Number.isFinite(totalEntries)) {
    errors.push("totalEntries must be a number");
  }

  if (!Number.isFinite(totalExits)) {
    errors.push("totalExits must be a number");
  }

  const trackId = body.trackId;
  if (
    trackId !== undefined &&
    trackId !== null &&
    typeof trackId !== "number" &&
    typeof trackId !== "string"
  ) {
    errors.push("trackId must be a number or string");
  }

  let timestamp = new Date();
  if (body.timestamp) {
    const parsedTimestamp = new Date(body.timestamp);
    if (Number.isNaN(parsedTimestamp.getTime())) {
      errors.push("timestamp must be a valid date");
    } else {
      timestamp = parsedTimestamp;
    }
  }

  if (errors.length > 0) {
    return {
      isValid: false,
      errors,
      event: null,
    };
  }

  return {
    isValid: true,
    errors: [],
    event: {
      busId,
      trackId,
      eventType,
      passengerCount,
      totalEntries,
      totalExits,
      isStaff: body.isStaff === undefined ? false : Boolean(body.isStaff),
      source: body.source || "ai-camera",
      timestamp,
    },
  };
}

module.exports = validateEvent;
