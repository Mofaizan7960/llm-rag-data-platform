# Developer API

The AcmeCloud REST API lets you build integrations that manage files, shares and users.
The base URL is https://api.acmecloud.example/v2 and all requests must use HTTPS.

## Authentication

Create a personal API token in Settings > Developer > API tokens. Tokens start with the
prefix `acme_` and must be sent in the `Authorization: Bearer <token>` header. Treat tokens
like passwords and never commit them to source control. Tokens expire after 90 days by
default; Business admins can enforce a shorter maximum lifetime. Applications that act on
behalf of other users must use OAuth 2.0 instead of personal tokens.

## Rate limits

| Plan     | Requests per minute (per user) |
|----------|--------------------------------|
| Free     | 60                             |
| Pro      | 100                            |
| Business | 600                            |

When you exceed the limit the API returns HTTP 429 Too Many Requests with a `Retry-After`
header that tells you how many seconds to wait. Use exponential backoff with jitter when
retrying.

## Core endpoints

- `GET /files` - list files and folders, paginated with a `cursor` parameter.
- `POST /files/upload` - upload a file of up to 5 GB with a multipart request.
- `POST /files/upload-sessions` - upload files larger than 5 GB in 100 MB chunks.
- `GET /files/{id}/versions` - list previous versions of a file.
- `POST /shares` - create a share link or invite collaborators.

## Webhooks

Webhooks notify your application about events such as `file.created`, `file.updated`,
`file.deleted` and `share.created`. Each delivery includes an `X-Acme-Signature` header:
an HMAC-SHA256 signature of the raw request body using your webhook secret. Always verify
the signature against the raw body before parsing JSON; a common mistake is computing the
signature over re-serialized JSON, which fails verification. Failed deliveries are retried
up to 5 times with exponential backoff.

## Errors

Errors return a JSON body with `code` and `message` fields. Common status codes are 400
(invalid request), 401 (missing or expired token), 403 (insufficient permissions),
404 (not found) and 429 (rate limited).
