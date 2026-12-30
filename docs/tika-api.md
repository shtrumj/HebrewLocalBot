# PBX contacts API

The PBX transcriber talks to Tika with one key: `TIKA_API_CONTACTS_QUERY`. Send it in the `X-API-Key` header. A browser login is not accepted, and the other Tika API keys do not open these endpoints. Send the key in the header so it is not written into the URL.

This deployment calls `https://tika.trot.co.il`. The same paths are used on whichever host `TIKA_CONTACTS_URL` points at.

That key covers the customer-contact directory as well as calls:

| Permission | What the transcriber can do |
| --- | --- |
| `contacts.lookup` | Find contacts by phone |
| `contacts.read` | Read one contact, or list a customer's contacts |
| `contacts.create` | Add a contact to a customer |
| `contacts.update` | Update an existing contact |
| `customers.search` | Find the customer a new contact belongs to |
| `calls.summaries` | Push a call summary |
| `calls.reminders` | Push a ticket reminder |
| `calls.bot` | Use the duplex call and contact channel |

```bash
curl -sS 'https://tika.trot.co.il/api/contacts/permissions' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

`200` returns the permission list and the channel URLs.

## Contact lookup by phone

Look up a contact from a full phone number. The response includes the customer name, the contact email, the contact's first and last name, and the ids needed to update that contact.

Local numbers and `+972` numbers are treated as the same number. The match is exact, against the contact mobile and the contact landline. A short fragment such as `050` is rejected.

## Request

```bash
curl -sS -G 'https://tika.trot.co.il/api/contacts/by-phone' \
  --data-urlencode 'phone=0501234567' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

`phone` can also be written as `050-123-4567` or `+972501234567`.

## Response

`200` with one object per matching contact:

```json
{
  "matches": [
    {
      "customer_name": "Example Ltd",
      "email": "ada@example.com",
      "first_name": "Ada",
      "last_name": "Lovelace",
      "id": 20,
      "customer_id": 10,
      "phone": "0501234567"
    }
  ]
}
```

No matching contact returns `200` and `"matches": []`.

## Errors

| Status | When |
| --- | --- |
| `400` | `phone` is missing or shorter than a full number |
| `401` | The `X-API-Key` header is missing or does not match `TIKA_API_CONTACTS_QUERY` |
| `503` | `TIKA_API_CONTACTS_QUERY` is not set on the server |

## Search customers

A new contact must belong to an existing customer. Search by part of the customer name, Hebrew name, English name, or alias.

```bash
curl -sS -G 'https://tika.trot.co.il/api/contacts/customers' \
  --data-urlencode 'q=Example' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

`200`:

```json
{
  "customers": [
    {
      "id": 10,
      "name": "Example Ltd",
      "hebrew_name": "דוגמה",
      "english_name": ""
    }
  ]
}
```

`q` must be at least 2 characters. Archived customers are omitted.

## Read contacts

List one customer's contacts, or every contact on a full phone number:

```bash
curl -sS -G 'https://tika.trot.co.il/api/contacts' \
  --data-urlencode 'customer_id=10' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

```bash
curl -sS 'https://tika.trot.co.il/api/contacts/20' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

A contact object looks like this:

```json
{
  "id": 20,
  "customer_id": 10,
  "customer_name": "Example Ltd",
  "first_name": "Ada",
  "last_name": "Lovelace",
  "email": "ada@example.com",
  "phone": "0501234567",
  "telephone": "",
  "job_title": "",
  "department": "",
  "notes": ""
}
```

`GET /api/contacts` needs `customer_id` or a full `phone`. A missing contact returns `404`.

## Create a contact

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/contacts' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "customer_id": 10,
    "first_name": "Ada",
    "last_name": "Lovelace",
    "phone": "+972501234567",
    "email": "ada@example.com",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1"
  }'
```

`customer_name` can be sent instead of `customer_id` when the name matches exactly one customer. `name` can be sent instead of `first_name` and `last_name`. `phone` is required and must be a full number. `email` is optional; when it is sent it must be a valid address. `telephone`, `job_title`, `department`, and `notes` are optional.

If the same customer already has that phone and name, Tika updates the existing contact and returns `"created": false`. Otherwise it creates the contact and returns `"created": true`.

`call_uuid` is optional. When it names a live call, Tika attaches the contact to that call so **קריאה חדשה** is prefilled with the new customer and contact.

`200`:

```json
{
  "created": true,
  "contact": {
    "id": 21,
    "customer_id": 10,
    "customer_name": "Example Ltd",
    "first_name": "Ada",
    "last_name": "Lovelace",
    "email": "ada@example.com",
    "phone": "+972501234567",
    "telephone": "",
    "job_title": "",
    "department": "",
    "notes": ""
  },
  "pending": null
}
```

## Update a contact

Send only the fields that changed.

```bash
curl -sS -X PATCH 'https://tika.trot.co.il/api/contacts/21' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "email": "ada.lovelace@example.com",
    "job_title": "מנהלת מערכות",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1"
  }'
```

`200` returns `{ "contact": { ... }, "pending": ... }`. A missing contact or customer returns `404`. A bad phone or email returns `400`.

## Contact channel

The same duplex channel used for live calls also carries contact messages. The transcriber can use REST, or send these types on `POST /api/calls/bot/events` and on the bot WebSocket:

| Type | Purpose |
| --- | --- |
| `customers.search` | `{ "q": "Example" }` |
| `contacts.list` | `{ "customer_id": 10 }` or `{ "phone": "0501234567" }` |
| `contact.lookup` | `{ "phone": "0501234567" }` |
| `contact.create` | Same fields as `POST /api/contacts` |
| `contact.update` | Same fields as `PATCH /api/contacts/{id}`, plus `contact_id` |

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/events' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "type": "contact.create",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "customer_id": 10,
    "name": "Ada Lovelace",
    "phone": "0501234567",
    "email": "ada@example.com"
  }'
```

Tika answers with `contact.create.ack` or `contact.update.ack`.

When a contact is created or updated, including from the Tika contacts screens, Tika also pushes `contact.created` or `contact.updated` to connected bot sockets and to `HEBREW_PBX_BOT_WEBHOOK_URL` when that URL is set:

```json
{
  "protocol_version": 1,
  "type": "contact.created",
  "source": "tika",
  "contact": {
    "id": 21,
    "customer_id": 10,
    "customer_name": "Example Ltd",
    "first_name": "Ada",
    "last_name": "Lovelace",
    "email": "ada@example.com",
    "phone": "0501234567"
  },
  "pending": null
}
```

`source` is `pbx` when the transcriber made the change, and `tika` when a signed-in user made it.

## Push a call summary

The PBX server sends a call summary to Tika. Tika stores it and links it to an open or in-progress ticket only after comparing the call with the tickets on that phone. The same `TIKA_API_CONTACTS_QUERY` key is required. Sending the same `external_id` again updates that summary and decides the link again.

`0501234567` and `+972501234567` are the same number. The summary is not written into the ticket notes.

`call_uuid` is the call id. `recording_url` is the address for listening to that call, for example `http://15.19.16.191:8000/calls/{call_uuid}`. Both are optional. The URL must start with `http://` or `https://`. On the linked ticket, האזנה לשיחה and תמלול מלא are shown to administrative users only.

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/summaries' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "external_id": "pbx-call-1001",
    "phone": "+972501234567",
    "summary": "הלקוחה לא מצליחה לפתוח את Outlook.",
    "started_at": "2026-12-13T09:30:00+02:00",
    "duration_seconds": 180,
    "direction": "inbound",
    "transcript": "אופציונלי. התמלול המלא, אם קיים.",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "recording_url": "http://15.19.16.191:8000/calls/c5cb937a5dc3560ae46d8d8a6efa24f1"
  }'
```

`200`:

```json
{
  "id": 1,
  "external_id": "pbx-call-1001",
  "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
  "recording_url": "http://15.19.16.191:8000/calls/c5cb937a5dc3560ae46d8d8a6efa24f1",
  "customer_name": "Example Ltd",
  "email": "ada@example.com",
  "first_name": "Ada",
  "last_name": "Lovelace",
  "linked": true,
  "open_tickets": [
    {
      "id": 8839,
      "status": "open",
      "issue": "לא מצליחה לפתוח את Outlook"
    }
  ],
  "candidates": [
    {
      "id": 8839,
      "status": "open",
      "issue": "לא מצליחה לפתוח את Outlook"
    }
  ]
}
```

`candidates` is every open ticket with that cellphone. `open_tickets` is the ticket the call was attached to.

- One open ticket for the number is attached.
- Several open tickets are attached only when the summary or transcript shares words with exactly one issue, and that issue shares more words than the others. Otherwise nothing is attached, `linked` is `false`, and `open_tickets` is `[]`.
- A number with no open ticket is still stored. Both lists are then `[]`.

A short number returns `400`. A missing or wrong key returns `401`. When the key is not configured the response is `503`.

The open-tickets queue and the ticket edit screen show a summary only on the ticket it was linked to. The full transcript appears on that ticket only when one was sent.

## Push a ticket reminder

Create a reminder connected to one support ticket. For this PBX API, `remind_at` is the **flash time** on every signed-in Tika page — typically **5 minutes before** the real event. For a restart at 12:00, send `remind_at` as 11:55. Tika stores the event as `remind_at + 5 minutes`. The flash includes the message and a link to that ticket, and stays available for 12 hours. The same `TIKA_API_CONTACTS_QUERY` key is required in the `X-API-Key` header. Sending the same `external_id` again updates the reminder.

On the ticket edit screen, support users can also add, edit, or delete reminders manually. Manual reminders take the **event time**; Tika flashes 5 minutes earlier. A **personal** reminder is visible only to the user who created it; shared reminders appear for everyone. Non-admin users must approve a blocking modal to continue when a reminder is due; each approval is audited per user. Admins see a dismissible flash with **אשר וסגור**, which records the same per-user approval so the reminder does not return for that admin. Beeps start when the reminder becomes due and stop on approve/dismiss.

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/reminders' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "external_id": "pbx-reminder-9437",
    "ticket_id": 9437,
    "message": "ביצוע ריסטרט לשרתי העמותה לקידום מקצועי",
    "remind_at": "2026-12-13T11:55:00+02:00",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1"
  }'
```

`200`:

```json
{
  "id": 1,
  "external_id": "pbx-reminder-9437",
  "ticket_id": 9437,
  "message": "ביצוע ריסטרט לשרתי העמותה לקידום מקצועי",
  "remind_at": "2026-12-13T09:55:00+00:00",
  "remind_at_display": "13/12/2026 11:55",
  "event_at": "2026-12-13T10:00:00+00:00",
  "event_at_display": "13/12/2026 12:00",
  "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
  "ticket_url": "/support/edit/9437",
  "source": "pbx",
  "status": "active",
  "is_personal": false,
  "created_by_user_id": null,
  "created_by_name": ""
}
```

| Field | Meaning |
| --- | --- |
| `external_id` | Stable id from the caller; upsert key |
| `ticket_id` | Existing support ticket the reminder links to |
| `message` | Text shown in the flash on all Tika screens |
| `remind_at` | When the flash becomes visible (ISO-8601 with timezone). Use event time minus 5 minutes |
| `call_uuid` | Optional call id from the PBX |
| `is_personal` | When true, only the creator sees/hears the reminder |
| `created_by_name` | Display name of the creator (hebrew name when set) |

`ticket_id` must be an existing support ticket. A missing ticket returns `404`. A missing or wrong key returns `401`. When the key is not configured the response is `503`. The ticket edit screen lists reminders next to the call summary and supports manual create/edit/delete for signed-in users.

## HebrewPBXBOT duplex bridge

When a customer call arrives, **HebrewPBXBOT** pushes events to Tika. Tika resolves the caller to a customer/contact, keeps a pending call context, and prefills **קריאה חדשה**: customer, contact/phone, and **תיאור הבעיה** from the live transcript/summary. The same `TIKA_API_CONTACTS_QUERY` key is required (`X-API-Key`, or `api_key` on the WebSocket URL).

Communication is **full duplex**:

| Direction | Transport | Purpose |
| --- | --- | --- |
| Bot → Tika | `POST /api/calls/bot/events` or `WSS /api/calls/bot/ws` | `hello`, `call.arrived`, `transcript.*`, `call.ended`, `protocol.adjust`, `customers.search`, `contacts.list`, `contact.lookup`, `contact.create`, `contact.update` |
| Tika → Bot | Bot WebSocket clients + optional `HEBREW_PBX_BOT_WEBHOOK_URL` | `hello.ack`, `*.ack`, `protocol.adjusted`, `ticket.opened`, `contact.created`, `contact.updated` |
| Tika → browsers | existing `/ws/calls` | Incoming-call bar + live create-form prefill |

Protocol version is currently `1`. Start with `hello` so both sides agree on capabilities and settings (`transcript_push_interval_ms`, `prefer_summary_for_issue`, `notify_browser`, `auto_prefill_issue`).

### Negotiate protocol

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/hello' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "protocol_version": 1,
    "client": "HebrewPBXBOT",
    "capabilities": [
      "call.arrived",
      "transcript.update",
      "transcript.final",
      "call.ended",
      "protocol.adjust",
      "ticket.opened",
      "customers.search",
      "contacts.list",
      "contact.lookup",
      "contact.create",
      "contact.update"
    ]
  }'
```

`200` returns `hello.ack` with `accepted_version`, Tika `capabilities`, `permissions`, `settings`, and `session_id`. The capability list includes the contact operations even when the client hello omitted them.

Adjust runtime settings from either side:

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/protocol/adjust' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "settings": {
      "prefer_summary_for_issue": true,
      "transcript_push_interval_ms": 2000,
      "notify_browser": true,
      "auto_prefill_issue": true
    }
  }'
```

### Call arrived → pending ticket prefill

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/events' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "type": "call.arrived",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "phone": "+972501234567",
    "direction": "inbound",
    "started_at": "2026-12-15T09:00:00+02:00",
    "caller_name": "Ada Lovelace"
  }'
```

Convenience alias: `POST /api/calls/bot/events/call-arrived` with the same body fields (without `type`).

`200` includes the resolved pending context:

```json
{
  "type": "call.arrived.ack",
  "protocol_version": 1,
  "pending": {
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "phone": "+972501234567",
    "customer_id": 10,
    "customer_name": "Example Ltd",
    "contact_id": 20,
    "contact_display_name": "Ada Lovelace",
    "email": "ada@example.com",
    "issue_draft": "",
    "create_ticket_url": "/support/create?call_uuid=c5cb937a5dc3560ae46d8d8a6efa24f1"
  }
}
```

Opening `/support/create?call_uuid=...` (or clicking **פתח קריאה חדשה** on the incoming-call bar) loads that pending context into the form.

### Live transcript → תיאור הבעיה

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/events' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "type": "transcript.update",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "summary": "הלקוחה לא מצליחה לפתוח את Outlook.",
    "transcript": "שלום, יש לי בעיה עם Outlook שלא נפתח."
  }'
```

Use `transcript.final` when the transcription is complete (or `POST /api/calls/bot/events/transcript?final=true`). By default `issue_draft` prefers `summary`, then falls back to `transcript`. The create form fills **תיאור הבעיה** from `issue_draft` and keeps updating while the agent has not overwritten it.

### End call / read pending

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/events' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{"type":"call.ended","call_uuid":"c5cb937a5dc3560ae46d8d8a6efa24f1"}'
```

```bash
curl -sS 'https://tika.trot.co.il/api/calls/bot/pending/c5cb937a5dc3560ae46d8d8a6efa24f1' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY"
```

### Duplex WebSocket

Either URL works (same handler):

```text
wss://tika.trot.co.il/api/calls/bot/ws?api_key=$TIKA_API_CONTACTS_QUERY
wss://tika.trot.co.il/ws/calls/bot?api_key=$TIKA_API_CONTACTS_QUERY
```

Send the same JSON messages as `POST /api/calls/bot/events`. Tika replies with `*.ack` on the socket and can also push `ticket.opened` when a support user saves a new ticket that was opened from that `call_uuid`.

Pending call state (including live transcript / `issue_draft`) is stored in Postgres so multi-worker Tika shares it. The create-ticket page also polls `/support/calls/bot-prefill` (by `call_uuid` or `phone`) so **תיאור הבעיה** updates live even when the browser WebSocket is on another worker.

Optional HTTP callback for Tika → bot when no socket is connected:

| Env | Meaning |
| --- | --- |
| `HEBREW_PBX_BOT_WEBHOOK_URL` | Bot endpoint that accepts Tika command JSON (`ticket.opened`, `contact.created`, `contact.updated`, `protocol.adjusted`, …) |

### Tika → bot command example

When a ticket is created from a pending call, Tika emits:

```json
{
  "protocol_version": 1,
  "type": "ticket.opened",
  "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
  "ticket_id": 9501,
  "ticket_url": "/support/edit/9501"
}
```

You can also push an arbitrary command:

```bash
curl -sS -X POST 'https://tika.trot.co.il/api/calls/bot/commands' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $TIKA_API_CONTACTS_QUERY" \
  -d '{
    "type": "ticket.linked",
    "call_uuid": "c5cb937a5dc3560ae46d8d8a6efa24f1",
    "payload": {"ticket_id": 9501}
  }'
```

| Status | When |
| --- | --- |
| `400` | Missing `call_uuid` / phone, bad settings, or unsupported `type` / protocol version |
| `401` | Missing or wrong API key |
| `404` | Unknown `call_uuid` for transcript/end before `call.arrived`, or unknown customer/contact |
| `409` | `customer_name` matches more than one customer |
| `503` | `TIKA_API_CONTACTS_QUERY` is not set |

## What this transcriber does

Saving a contact from a call writes the local customer record, then searches Tika for the served customer. When one Tika customer matches, the transcriber creates or updates that contact with `POST /api/contacts` or `PATCH /api/contacts/{id}` and sends the call share id as `call_uuid`. When several customers match, the call form asks which Tika customer the contact belongs to. A contact created or updated in Tika is also received on the bot socket as `contact.created` or `contact.updated` and stored locally.
