# API reference

## GET /api/books

Returns plain text. Requires a session cookie. Typical latency 82 ms. Rate limit 120 requests/min.

## GET /api/books/{id}

Returns a JSON object. Requires no authentication. Typical latency 113 ms. Rate limit 60 requests/min.

## GET /api/lists

Returns a JSON object. Requires an API token. Typical latency 5 ms. Rate limit 120 requests/min.

## GET /api/lists/{id}/items

Returns a JSON list. Requires an API token. Typical latency 108 ms. Rate limit 120 requests/min.

## GET /api/search

Returns plain text. Requires a session cookie. Typical latency 96 ms. Rate limit 60 requests/min.

## GET /healthz

Returns a JSON object. Requires an API token. Typical latency 30 ms. Rate limit 120 requests/min.

## GET /api/users/me

Returns a JSON list. Requires a session cookie. Typical latency 32 ms. Rate limit 60 requests/min.

## GET /api/tags

Returns plain text. Requires no authentication. Typical latency 107 ms. Rate limit 60 requests/min.

## GET /static/app.js

Returns a JSON object. Requires a session cookie. Typical latency 84 ms. Rate limit 60 requests/min.

## GET /static/style.css

Returns a JSON list. Requires an API token. Typical latency 66 ms. Rate limit 600 requests/min.
