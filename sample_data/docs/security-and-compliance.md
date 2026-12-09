# Security and Compliance

Security is built into every AcmeCloud plan. This page describes encryption, account
protection, single sign-on, data residency and our compliance certifications.

## Encryption

All files are encrypted at rest with AES-256 and in transit with TLS 1.3. Encryption keys
are rotated automatically and stored in a hardware security module (HSM).

## Two-factor authentication (2FA)

We strongly recommend enabling 2FA from Settings > Security. Supported methods are
authenticator apps (TOTP) and hardware security keys (WebAuthn / FIDO2). SMS codes are
available but not recommended. When you enable 2FA you receive 10 single-use recovery codes;
store them somewhere safe. Business admins can require 2FA for every member of the
organization.

## Suspicious login alerts

When we detect a sign-in from a new device or an unusual location, we email you a
suspicious login alert. If you do not recognize the activity, change your password
immediately, sign out all sessions from Settings > Security > Active sessions and enable 2FA.

## Single sign-on (SSO) and SCIM

Business plans support SAML 2.0 single sign-on with identity providers such as Okta,
Microsoft Entra ID (Azure AD) and Google Workspace. Configure SSO in Admin Console >
Security > Single sign-on. User provisioning and deprovisioning can be automated with SCIM.

## Data residency

Business organizations can store their data in the United States or the European Union.
The region is chosen when the organization is created. Moving an existing organization to
a different region is done by support and takes up to 14 days.

## Compliance

AcmeCloud is SOC 2 Type II certified and ISO 27001 certified, and supports GDPR compliance
with a Data Processing Agreement (DPA). A HIPAA Business Associate Agreement (BAA) is
available on Business plans. Customers can download the latest SOC 2 report from the Trust
Center after signing an NDA.

## Audit logs

Business plans include audit logs of sign-ins, file activity, sharing changes and admin
actions. Audit logs are retained for 365 days and can be exported as CSV from Admin
Console > Reports.

## Reporting a vulnerability

Please report security issues to security@acmecloud.example. We respond within 2 business
days and run a public bug bounty program.
