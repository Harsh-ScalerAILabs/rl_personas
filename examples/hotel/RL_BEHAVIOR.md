# Hotel activity contract

This example supports only the three operations implemented by `HotelAdapter`.
The adapter supplies real booking ownership, room availability and completed-stay
experience. Payments, refunds and staff responses are not implemented or enabled.

```rl-behavior
{
  "version": 1,
  "environment": "A hotel reservation site with room bookings, cancellations and reviews of completed stays.",
  "instructions": "Act like the specified guest. Book only when there is a real trip need. Cancel when the guest's trip is cancelled. Reviews must describe only the supplied stay experience.",
  "personas": [
    {
      "id": "alice",
      "preferences": {
        "travel": "business",
        "style": "concise"
      }
    },
    {
      "id": "bob",
      "preferences": {
        "travel": "family",
        "style": "balanced, specific feedback"
      }
    },
    {
      "id": "cara",
      "preferences": {
        "travel": "budget leisure",
        "style": "friendly"
      }
    }
  ],
  "activity": {
    "max_per_tick": 3,
    "max_per_window": 12,
    "window_s": 3600,
    "participation": 1.0
  },
  "actions": {
    "create_booking": {
      "enabled": true,
      "weight": 3,
      "cooldown_s": 0,
      "max_per_episode": 2,
      "preconditions": [
        "available room",
        "within budget",
        "valid future dates"
      ]
    },
    "cancel_booking": {
      "enabled": true,
      "weight": 1,
      "cooldown_s": 0,
      "max_per_episode": 2,
      "preconditions": [
        "owns active booking",
        "before check-in"
      ]
    },
    "write_review": {
      "enabled": true,
      "weight": 2,
      "cooldown_s": 0,
      "max_per_episode": 2,
      "preconditions": [
        "owns completed stay",
        "no previous review"
      ],
      "instructions": "Choose a 1–5 rating and write a short review grounded in stay_experience."
    }
  },
  "capabilities": {
    "create_booking": {
      "method": "POST",
      "path": "/bookings",
      "description": "create booking",
      "input_schema": {
        "type": "object",
        "properties": {
          "body": {
            "type": "object",
            "properties": {
              "room_id": {
                "type": "string"
              },
              "start_day": {
                "type": "integer",
                "minimum": 0
              },
              "end_day": {
                "type": "integer",
                "minimum": 1
              }
            },
            "required": [
              "room_id",
              "start_day",
              "end_day"
            ],
            "additionalProperties": false
          }
        },
        "additionalProperties": false,
        "required": [
          "body"
        ]
      },
      "contract_hash": "5f443fc9e72d60ea55baa2c5669245b0c350ae11e3ac522f8ddfacd076e5d1e3",
      "status": "verified",
      "reason": "",
      "evidence": "examples.hotel_activity.verify_handlers: isolated SQLite service checks"
    },
    "cancel_booking": {
      "method": "POST",
      "path": "/bookings/{booking_id}/cancel",
      "description": "cancel booking",
      "input_schema": {
        "type": "object",
        "properties": {
          "path": {
            "type": "object",
            "properties": {
              "booking_id": {
                "type": "string"
              }
            },
            "additionalProperties": false,
            "required": [
              "booking_id"
            ]
          }
        },
        "additionalProperties": false,
        "required": [
          "path"
        ]
      },
      "contract_hash": "f60a4062a1882a8daf01ddbdf8987b2ac886c9d2e28f86455ad58814c4794574",
      "status": "verified",
      "reason": "",
      "evidence": "examples.hotel_activity.verify_handlers: isolated SQLite service checks"
    },
    "write_review": {
      "method": "POST",
      "path": "/bookings/{booking_id}/reviews",
      "description": "write review",
      "input_schema": {
        "type": "object",
        "properties": {
          "path": {
            "type": "object",
            "properties": {
              "booking_id": {
                "type": "string"
              }
            },
            "additionalProperties": false,
            "required": [
              "booking_id"
            ]
          },
          "body": {
            "type": "object",
            "properties": {
              "rating": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5
              },
              "text": {
                "type": "string",
                "minLength": 5,
                "maxLength": 1200
              }
            },
            "required": [
              "rating",
              "text"
            ],
            "additionalProperties": false
          }
        },
        "additionalProperties": false,
        "required": [
          "path",
          "body"
        ]
      },
      "contract_hash": "a1420180fe716fc21ca7968aabff879305744828ba66fff0ce76d8684c851be6",
      "status": "verified",
      "reason": "",
      "evidence": "examples.hotel_activity.verify_handlers: isolated SQLite service checks"
    }
  }
}
```

The generated capability inventory is updated with `activity_cli sync`. Human
preferences and rules above remain authored content. A running episode pins its
contract; explicitly reset to adopt a newly synchronized contract.
