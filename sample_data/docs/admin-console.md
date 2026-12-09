# Admin Console (Business)

The Admin Console is where Business administrators manage users, groups, storage, devices
and security settings for their organization.

## Admin roles

- Super Admin: full control of the organization, including billing and security settings.
- User Admin: add, remove and edit users and groups.
- Billing Admin: manage payment methods, invoices and seats.
- Support Admin: view users and reset passwords and 2FA, without changing settings.

## Adding users

Add users one at a time, import them in bulk from a CSV file, or provision them
automatically with SCIM from your identity provider. New users receive an invitation email
that is valid for 7 days. Every user added consumes a paid seat.

## Groups

Groups make it easy to share folders with whole teams. When a user is added to a group they
automatically get access to the folders shared with that group.

## Storage quotas

Business storage is pooled at 5 TB per user. Admins can set an individual quota per user
from Users > Storage to stop a single person from consuming the shared pool.

## Device management and remote wipe

Admins can see every device linked to a user under Users > Devices. If a device is lost or
stolen, choose Remote wipe: AcmeCloud files are deleted from that device the next time it
connects to the internet, and the device is unlinked.

## Removing users (deprovisioning)

When someone leaves the organization, suspend or delete their account from Users. Before
deleting a user, transfer their files to another member; if you do not, the files are kept
for 30 days and then permanently deleted. Deleting a user frees the paid seat at the next
billing cycle.

## Reports

Admin Console > Reports includes storage usage, active users, sharing activity and the
audit log export.
