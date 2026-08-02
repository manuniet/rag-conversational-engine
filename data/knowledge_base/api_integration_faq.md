# API Integration FAQ

## Getting API Keys
Developers can generate API keys from the Developer Dashboard after creating a business
account. Each application receives a separate client ID and client secret for the
sandbox environment and the live environment. Live keys are issued only after the
integration passes a basic compliance review.

## Sandbox Testing
The sandbox environment mirrors production behavior using simulated funds and test card
numbers, so integrations can be fully exercised without moving real money. Sandbox test
accounts can be created from the Developer Dashboard and reset at any time without
affecting production data.

## Authentication
The API uses OAuth 2.0 client-credentials flow. Access tokens are valid for 8 hours and
must be refreshed before expiry; the API returns a 401 Unauthorized response with an
`expired_token` error code when a request is made with an expired token.

## Webhook Events
Webhooks can be configured in the Developer Dashboard to receive real-time notifications
for events such as `payment.completed`, `payment.failed`, `dispute.opened`, and
`refund.issued`. Webhook payloads are signed with an HMAC-SHA256 signature in the
`X-Signature` header so that receivers can verify the request originated from the
platform. Failed webhook deliveries are retried with exponential backoff for up to 24
hours.

## Rate Limits
The standard API tier allows 100 requests per minute per client ID. Requests beyond the
limit receive a 429 Too Many Requests response with a `Retry-After` header. Verified
business integrations with high volume needs can request an increased rate limit through
the Developer Dashboard.

## Common Integration Errors
A `400 invalid_request` typically indicates a missing required field or malformed JSON
body. A `403 insufficient_scope` indicates the API key does not have permission for the
requested operation and must be reconfigured in the Developer Dashboard. A
`422 validation_error` indicates the request was well-formed but failed a business rule,
such as attempting a transfer above the account's configured limit.
