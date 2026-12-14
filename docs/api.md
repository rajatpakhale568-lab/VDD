# VDD API

Base URL: `http://localhost:8000`

## Authentication

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/register` | Register a user |
| POST | `/auth/login` | Return access and refresh JWTs |
| GET | `/auth/me` | Return the authenticated user |

Send bearer tokens as `Authorization: Bearer <access_token>`.

## Assessments

| Method | Endpoint | Description |
|---|---|---|
| POST | `/assessments` | Multipart upload with `files`, `make`, `model`, `year`, `fuel_type`, `plate_number` and `city_tier` |
| GET | `/assessments` | List current user's assessments |
| GET | `/assessments/{id}` | Assessment detail |
| GET | `/assessments/{id}/report` | Download PDF |
| POST | `/assessments/{id}/feedback` | Submit accuracy feedback |

## Admin and Health

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/admin/stats` | Admin statistics |

OpenAPI documentation is available at `/docs`.
