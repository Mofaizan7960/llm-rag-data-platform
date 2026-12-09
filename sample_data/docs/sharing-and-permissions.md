# Sharing and Permissions

AcmeCloud lets you share individual files or whole folders with people inside and outside
your organization.

## Roles

| Role      | Can view | Can comment | Can edit and upload | Can manage sharing |
|-----------|----------|-------------|---------------------|--------------------|
| Viewer    | yes      | no          | no                  | no                 |
| Commenter | yes      | yes         | no                  | no                 |
| Editor    | yes      | yes         | yes                 | no                 |
| Owner     | yes      | yes         | yes                 | yes                |

A shared folder can have up to 1,000 collaborators. Files in a shared folder count against
the storage quota of the folder owner only.

## Share links

Anyone with a share link can open the file or folder. Links are view-only by default.
On Pro and Business plans you can protect a link with a password and set an expiry date;
after the expiry date the link stops working automatically. To revoke a link, open
Share > Manage links and delete it. Deleting a link takes effect immediately.

## Transferring ownership

The owner of a file or folder can transfer ownership to another collaborator from
Share > Advanced > Transfer ownership. On Business plans, ownership can only be transferred
to a member of the same organization. To give files to someone outside your organization,
share a copy instead.

## External sharing controls (Business)

Business administrators can control sharing with people outside the organization from the
Admin Console > Settings > Sharing. Options are: allow external sharing, allow it only with
approved domains, or disable external sharing completely. If you see the message
"External sharing is disabled by your administrator", contact your AcmeCloud admin.

## Link access logs (Business)

Business plans record who opened each share link, from which IP address and when. Owners can
see the log under Share > Manage links > Activity. Admins can export link activity from the
audit log.
