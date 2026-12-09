# Desktop Sync Troubleshooting

Use this guide when the AcmeCloud desktop client stops syncing, shows an error code or
creates conflicted copies.

## First steps

1. Check the status icon in the system tray or menu bar. A paused icon means sync was
   paused manually or by battery saver mode.
2. Click Pause and then Resume sync.
3. Quit and restart the desktop client.
4. Make sure you are running the latest version (Help > Check for updates).

If the problem continues, export diagnostic logs from Help > Diagnostics > Export logs and
attach them to your support ticket.

## Error codes

| Code  | Meaning                                         | How to fix                                                        |
|-------|-------------------------------------------------|-------------------------------------------------------------------|
| E1001 | Authentication expired                          | Sign out of the desktop client and sign back in.                   |
| E2002 | Not enough local disk space                     | Free up disk space or use selective sync to sync fewer folders.    |
| E3003 | File too large                                  | Files above 50 GB cannot be synced; split or compress the file.    |
| E4004 | Path too long                                   | Windows limits paths to 260 characters; shorten folder names.      |
| E5005 | File locked by another application              | Close the application that has the file open, then resume sync.    |

## Sync stuck on "Indexing" or "Preparing"

Large folders (more than 300,000 files) can take several hours to index the first time.
If indexing has not progressed for more than 24 hours, rebuild the sync index from
Preferences > Advanced > Rebuild sync index. Rebuilding does not delete any files but can
take a while on large accounts.

## Conflicted copies

When the same file is edited on two devices before either change has synced, AcmeCloud keeps
both versions. The second version is saved as "filename (conflicted copy YYYY-MM-DD).ext".
Open both files, merge the changes you need and delete the copy you no longer want. To avoid
conflicts, let sync finish before editing a file on another device.

## Selective sync

Selective sync lets you choose which folders are downloaded to a computer, which saves disk
space. Open Preferences > Sync > Choose folders and untick the folders you do not need on
this device. Unticked folders stay safely in the cloud and remain available in the web app.

## Proxy and firewall

The desktop client needs outbound HTTPS (port 443) access to *.acmecloud.example. If your
company uses a proxy, configure it in Preferences > Network.
