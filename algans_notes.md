we need to fix the issue where LAG / prolonged lack of shticker book leads
to a backtoPG reset. (technically its prolonged lack of coords that leads to this)
instead, hold off, the situation may recover itself. if it never recovers for several 
minutes, the bot ends gracefully.
  -> potentially fixed, we'll have to wait and see.

wrong-door / wrong-tunnel recovery is still buggy and non-functional.
  -> partially addressed; some places e.g. pet shop still don't work due to
     wrong interior layout being loaded.


fishing: agent did some mild testing, seemed legit even in POSTED input.
  - still need to implement all fishing docks
  - need to improve accuracy
  - need to remove f1 bubble during fishing