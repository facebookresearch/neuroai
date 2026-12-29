.. note::
   **Concepts at a glance:**
   ``Study`` → ``Events DataFrame`` → ``Transforms`` → ``Segmenter`` → ``Dataset`` → ``DataLoader``

   Everything stays lightweight (metadata only) until data is accessed
   or prepared.
   Every step is cacheable via ``exca``.
