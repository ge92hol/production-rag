# Platform Onboarding Guide

This guide is for engineers joining a product team that deploys to the Orbit platform.
Orbit is the fictional internal platform used in this sample corpus.

## Accounts and VPN

Every engineer receives a single sign-on (SSO) account on their first day. The SSO
account gives access to the source repositories, the Service Desk and the internal wiki.

Remote access to internal systems requires the WireGuard VPN. Download your personal
WireGuard profile from the self-service portal at `https://portal.orbit.internal/vpn`.
VPN profiles are rotated every 180 days; the portal emails a reminder 14 days before a
profile expires.

## Requesting access to the staging environment

Staging access is requested through a Service Desk ticket of type **ACCESS-REQ**.

1. Open an ACCESS-REQ ticket and select the environment `staging`.
2. Name the services you need and the reason for access.
3. The request must be approved by your team lead **and** by the Platform on-call engineer.

Approved staging access is normally granted within one business day. Staging access
expires after **90 days** and must be renewed with a new ACCESS-REQ ticket.

## Requesting access to production

Production access is never permanent. Before requesting it you must complete the
security training module **SEC-201**.

Production access requires approval from your Engineering Manager and from the Security
team. Approved access is granted through the Keyhole break-glass tool and is time-boxed to
**8 hours**; every Keyhole session is recorded and reviewed weekly by Security.

## Development environments

Each engineer may run up to two personal development environments. Idle development
environments are shut down automatically after 72 hours without activity.
