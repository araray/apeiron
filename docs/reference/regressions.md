# Regression catalog

Spec Part 20 names 22 permanent regression fixtures, T01 to T22. This page maps each clause of each fixture's assertion to the tests that exercise it. Where no test does, it states the gap.

The source is `tests/regression_catalog.json`; this page is printed from it by `scripts/regression_catalog.py`. The `RegressionCatalog.*` tests fail when a named test no longer exists, when a clause has neither tests nor a stated gap, or when this page is stale.

Names are cited as follows:

- `Suite.Name` is a GoogleTest test in `tests/`;
- `py:file::name` is a Python test in `bindings/python/tests/`;
- `rust:file::name` is a Rust test in `bindings/rust/tests/`;
- `ctest:name` is a ctest registered in `CMakeLists.txt`.

There are 92 clauses. 91 are covered, 9 of them with a stated limit; 1 is an open gap. A gap may still cite the nearest tests.

## Open gaps

- **T14**, Partial store: The format has no partial state to report. A save writes its image beside the live one and moves the image offset, the counters and the digest last; without room for two images it writes in place under a write journal. An interrupted save therefore leaves the previous store, and a store whose records do not match the committed digest (a mix of two saves) or fail verification is withheld as invalid. STO-04 places presence and validity in an upgraded descriptor, not yet specified; until then "partial" cannot be told apart from "invalid".

## T01

Ordered and shuffled line agree or explicitly stop. Square completes at √2

Contracts: TDA-01.

- **Ordered and shuffled line agree or explicitly stop**
  - `PersistentHomologyGrades.OrderedAndShuffledLineAgreeOrExplicitlyStop`
  - `PersistentHomologyGrades.LineNeverGetsLoopsFromACappedTriangleList`
  - `HomologyOracle.ABoundedLineReturnsACompletedPrefixOrRefuses`
  - `HomologyOracle.ShufflingIdsPreservesTheMultiset`
- **Square completes at √2**
  - `PersistentHomologyGrades.UnitSquareCompletesAtSqrt2`
  - `PersistencePanelCompute.SquareCompletesAtSqrt2`

## T02

Zero-length pair has no nonfinite state or sentinel. Direct unit flow is conserved

Contracts: PTH-01, PTH-02.

- **Zero-length pair has no nonfinite state or sentinel**
  - `PhysarumTest.ZeroLengthPairHasNoNonfiniteStateOrSentinel`
  - `PhysarumTest.ZeroLengthComponentsAreContractedAndExpanded`
- **Direct unit flow is conserved**
  - `PhysarumTest.DirectUnitFlowIsConservedAndTheFieldStaysAtOne`

## T03

Repeated scan, duplicate operation, expiry and copy of evidence cannot inflate support

Contracts: EVO-01, EVO-02.

- **Repeated scan cannot inflate support**
  - `ProposalTest.AProposalSetIsRecordedOnceAndChangesNoRelation`
  - `LinkEvidence.RepeatedScansOverUnchangedEvidenceAreStable`
  - `ProposalTest.TheSetReadsOnlyCommittedEvidence`
- **Duplicate operation cannot inflate support**
  - `ProposalTest.DecisionsCarryRevisionsReasonsAndOperationIds`
  - `CurationTest.RetryWithTheSameOperationIdChangesNothing`
  - `RingBranches.OperationIdsMakeRetriesSafe`
- **Expiry cannot inflate support**
  - `ProposalTest.ExpiryIsReadAtTheEvaluationTimeAndThenRecorded`
  - `ProposalTest.AnAcceptanceAddsNoSupportBeforeOrAfterItsExpiry`
- **Copy of evidence cannot inflate support**
  - `ProposalTest.ACopiedSourceRaisesTheScoreButAddsNoRoot`
  - `EvidenceFamilies.SourcesAndCopiesFormFamiliesNamedByTheirEarliestRow`
  - `ProposalTest.EachSourceIsAFamilyAndACopyJoinsItsOriginal`

## T04

CH motifs, cap zero, late high score and worker counts agree with independent enumeration

Contracts: LNK-01, LNK-02, LNK-03.

- **CH motifs agree with independent enumeration**
  - `LinkScores.EveryMethodMatchesTheIndependentEnumerator`
  - `LinkBounds.ExactTopKAgreesWithIndependentEnumerationForEveryWorkerCount`
  - `LinkScores.WorkedControlsOnADiamond`
- **Cap zero**
  - `LinkScores.CapZeroReturnsAnEmptyCompleteSetWithoutScanning`
  - `LinkBounds.ZeroCapScansNothingAndInsertsNothing`
- **Late high score**
  - `LinkScores.ALateHighScoreWinsTheOnlySlot`
  - `LinkBounds.LateHighScoreWinsAtKOne`
- **Worker counts agree**
  - `LinkScores.WorkerCountsAgree`
  - `LinkScores.MaxWorkGivesTheSamePartialCutForAnyWorkerCount`
  - `LinkBounds.ExactTopKAgreesWithIndependentEnumerationForEveryWorkerCount`

## T05

Pinned reads survive branch replacement, cancellation and callbacks

Contracts: ARC-01, ARC-02, ARC-03.

- **Pinned reads survive branch replacement**
  - `PinnedViewTest.PinnedReadsSurviveEveryKindOfChange`
  - `RingBranches.ANewerParentLeavesOldReadsCoherentAndRefusesOldWrites`
  - `py:test_session.py::test_pinned_executor_reads_one_generation`
- **Pinned reads survive cancellation**
  - `PinnedViewTest.ResultsCarryTheGenerationTheyWereAdmittedAt`
  - `Cql2Ring.AV2ResultOutlivesItsSessionAndACancelStopsOnlyItsCall`
  - `PinnedViewTest.PinnedReadsSurviveCancellation`
- **Pinned reads survive callbacks**
  - `PinnedViewTest.ContextOutlivesTheViewAndReadsStayConstantAcrossThreads`

## T06

Old generation remains valid at every failed migration checkpoint

Contracts: STO-01, STO-02, STO-03.

- **Old generation remains valid at every failed migration checkpoint**
  - `Migrate.EveryFailedCheckpointKeepsTheOldFileAndNamesNothing`
  - `Migrate.AFileDamagedBetweenWritingAndCheckingFailsAndIsRemoved`
  - `FormatV2Writer.PublishingIsWholeAndNeverReplacesAFile`
  - `FormatV2Snapshot.EveryFlippedBitOutsideAlignmentPaddingAndEveryTruncationIsRefused`
  - `Collection.EveryWriteBoundaryLeavesAReadableCollection`
  - `Collection.AnInvalidRootOrObjectIsReportedAndTheRecoveryPointStaysReadable`
  - `Migrate.StrictRefusesCurationFormatTwoCannotCarry`
  - Limit: Two publication paths with different failure modes. Sealed collection publication (STO-03: objects, generations and CURRENT) is covered: a publication interrupted at each write boundary leaves the previous generation readable, and an invalid root or object leaves the recovery point readable. The mutable arena's append and recovery are covered under T16 (write journal, staged appends). A migration's checkpoints are those of the file-level migration: the old file stays byte-identical, and with --strict nothing is written when the source holds curation format 2 does not carry.

## T07

Unicode reconstruction, traceable source spans, missing and reordered batches

Contracts: ID-01, ID-02, ING-01, ING-02, ING-03.

- **Unicode reconstruction**
  - `UnicodeChunking.ChunksAreWholeClustersThatCoverTheText`
  - `Grapheme.ChunksNeverCutACluster`
  - `Grapheme.UnicodeConformanceSuite`
  - `UnicodeChunking.AnOversizedClusterIsKeptWhole`
- **Traceable source spans**
  - `LineageTest.EveryPassageCitesItsSourceBytes`
  - `LineageTest.UnknownStaleAndChangedSourcesAreReported`
- **Missing batches**
  - `IngestCheckpoints.AFailedCheckpointKeepsTheEarlierOnesAndResumeFinishes`
  - `LineageTest.PassageKeysIgnoreOrderAndMissingSources`
  - `IngestRejections.DefaultRunWritesNothingPartialRunRecordsTheLedger`
  - `PublicationBoundary.AForeignOrMissingLedgerNeverCertifiesAResume`
- **Reordered batches**
  - `LineageTest.PassageKeysIgnoreOrderAndMissingSources`
  - `CliIngest.ParallelThreadsByteIdenticalAndSameCql`
  - `IngestCheckpoints.ACheckpointedRunHoldsWhatOneRunHolds`
  - `IngestCheckpoints.AReorderedRetryFillsTheMissingBatchAndAForeignReceiptIsRefused`
  - Limit: The retry reads its sources in another order after a rolled-back batch; the CLI publishes batches in sequence, so batches never complete concurrently.

## T08

Negative IP, duplicate ties, filtering, self exclusion and rank witnesses

Contracts: RET-01, RET-02, GRA-01, GRA-02, GRA-03.

- **Negative IP**
  - `SearchHarnessTest.NegativeInnerProductsRankAndProjectSafely`
  - `HnswSelectionTest.AllNegativeInnerProductKeepsTheNearestOnOverflow`
  - `HnswSelectionTest.NegativeDistanceOverflowEvictsTheFarthestNotSlotZero`
- **Duplicate ties**
  - `SearchHarnessTest.DuplicateTiesRankByEntityIdEveryTime`
  - `HnswSelectionTest.DuplicatesAndTiesBuildReproducibly`
- **Filtering**
  - `SearchHarnessTest.RetiredEntitiesAreFilteredAndUnderfillIsReported`
- **Self exclusion**
  - `SearchHarnessTest.RecallCurveExcludesSelfAndWitnessesRealMisses`
  - `Cql2Ring.NearestLeavesOutItselfAndMaskedRows`
- **Rank witnesses**
  - `SearchHarnessTest.RecallCurveExcludesSelfAndWitnessesRealMisses`
  - `GraphQualityTest.ExactRowsScoreOneAndALostNeighborIsTheWitness`

## T09

Noise-only Mapper, change of units, reversed orientation and isolated communities

Contracts: STR-01, STR-02.

- **Noise-only Mapper**
  - `MapperT09.NoiseOnlyStaysUnassignedWithNoFallbackGroup`
- **Change of units**
  - `MapperT09.AChangeOfUnitsInTheLensChangesNothing`
- **Reversed orientation**
  - `MapperT09.ReversingEveryRelationChangesNothing`
  - `LouvainT09.ReversingEveryRelationGivesTheSamePartition`
- **Isolated communities**
  - `LouvainT09.IsolatedRowsAreSingletonsAndNoRelationsIsUndefined`
  - `Cql2Ring.CommunityExportsTheObjectiveAndSaysWhenItIsUndefined`

## T10

Script errors, API parity, stable result lifetimes and exported replay

Contracts: CQL-01, CQL-02, API-01, API-02, EXP-01, EXP-02.

- **Script errors**
  - `Cql2Ring.ACheckErrorRunsNothingAndHasNoContext`
  - `Cql2Ring.ARuntimeErrorStopsTheScriptAndEarlierWorkStays`
  - `py:test_cql2.py::test_errors_are_typed_with_byte_ranges`
  - `Cql2Fuzz.MutatedGoldenRequestsGiveOneTypedOutcome`
  - `Cql2Fuzz.ExtremesAreRefusedWithinTheLimits`
  - `Cql2Ring.ExecutionUnderSeededOptionValuesGivesTypedRecords`
- **API parity**
  - `Cql2Ring.TheCAbiRunsTheSameRecordsAsTheCppSession`
  - `py:test_cql2.py::test_python_and_the_cli_produce_the_same_records`
  - `rust:cql2_parity.rs::rust_and_the_cli_produce_the_same_records`
- **Stable result lifetimes**
  - `Cql2Ring.CResultsAndSessionsOutliveTheHandlesTheyCameFrom`
  - `Cql2Ring.NamedResultsAreImmutableAcrossSubmissions`
  - `py:test_cql2.py::test_results_are_frozen_and_outlive_the_session`
  - `rust:cql2_parity.rs::state_persists_and_outlives_the_arena_session`
- **Exported replay**
  - `Cql2Ring.RestoreReopensASavedBranchInAnotherSession`
  - `RingBranches.ASavedExperimentReopensInAFreshSessionWithTheSameHeadViewAndWitnesses`
  - `Bundle.AReviewBundleHoldsTheWitnessesARecipeAndOnlySharedText`
  - `Cql2Ring.ADamagedSavedRecordRestoresOrIsRefusedWithATypedError`
  - `py:test_cql2.py::test_a_terminal_and_a_notebook_reopen_the_same_experiment`

## T11

Scoped packets, host bypass, forgotten source and token overrun

Contracts: ID-03, INT-01.

- **Scoped packets**
  - `PacketArena.AForgottenSourceNeverReachesAScopedPacket`
  - `PacketArena.APacketIsReproducibleAndNamesItsRequest`
- **Host bypass**
  - `RerankArena.OnDriftTheUpstreamOrderIsReturnedUnchanged`
  - `RerankArena.TheReceiptBindsTheRevisionTheOrderAndTheGeneration`
- **Forgotten source**
  - `PacketArena.AForgottenSourceNeverReachesAScopedPacket`
  - `PacketArena.AChangedOrMissingSourceIsMarkedStale`
- **Token overrun**
  - `PacketArena.NoBudgetEverOverrunsItsCap`
  - `PacketSelection.NeverAboveTheCapAndDeterministic`

## T12

No demo fallback, presentation accessibility, declared limits and resolved settings

Contracts: UX-01, UX-02, OPS-01.

- **No demo fallback**
  - `ArenaSessionTest.NamedArenaNeverFallsBackToTheDemo`
- **Presentation accessibility**
  - `AccessibleRender.EdgeTypesReadWithoutColor`
  - `AccessibleRender.DescriptionIsAPlainTextEquivalent`
  - `AccessibleRender.LinePatternsSetTheirShareOfSteps`
- **Declared limits**
  - `MapCeiling.AboveItGroupsCarryMemberCountsAndTheNeighbourhoodIsDrawnInFull`
  - `QueryLimits.ReturnedRowListsAreCutWithPartialStatus`
  - `Cql2Ring.CLimitsApplyToLaterSubmissionsAndPartialIsExitFive`
  - Limit: The spec does not define the phrase; this maps it to the UX-02 visible-node ceiling and the CQL row and plan limits that report partial results.
- **Resolved settings**
  - `Doctor.ReportsBuildIpcAndConfigurationSources`
  - Limit: The doctor shows each value and the layer it came from, not the component that consumes it.

## T13

Predict then annotate. Verify note survives and reopened committed relations equal the original. Repeat with flow, tags, metadata and retries

Contracts: PRD-04, EVO-03.

- **Predict then annotate; note survives and reopened committed relations equal the original**
  - `PersistenceIsolationTest.NoteAfterPredictCommitsOnlyTheNote`
  - `PersistenceIsolationTest.ShellPredictThenNoteLeavesNoHallucinatedEdge`
- **Repeat with flow**
  - `PersistenceIsolationTest.PathfindFlowStateIsNotCommittedByANote`
- **Repeat with tags and metadata**
  - `PersistenceIsolationTest.TagsAndMetadataAfterPredictCommitNoEdges`
- **Repeat with retries**
  - `PersistenceIsolationTest.RepeatedNotesNeverLeakPredictions`

## T14

Distinguish absent, ambiguous, explicitly empty, partial, invalid and populated stores. Never silently reconstruct curated state

Contracts: STO-04, GRA-04.

- **Absent store**
  - `StoreStatesTest.AbsentStoreDerivesALabelledProjection`
- **Ambiguous store**
  - `StoreStatesTest.LegacyZeroCountStaysAmbiguousNotEmpty`
  - `StoreStatesTest.FreshArenaWithoutSaveIsUnsavedNotEmpty`
- **Explicitly empty store**
  - `StoreStatesTest.CommittedEmptyLoadsZeroArcsAndNeverDerives`
  - `StoreStatesTest.NoteOnCommittedEmptyKeepsItEmpty`
- **Partial store**
  - `Corruptions/WithheldStoreTest.ViewIsWithheldAndNoWriterOverwritesTheStore/InconsistentHeader`
  - `EdgeStoreTest.AnInterruptedSaveLeavesThePreviousImageWhole`
  - `EdgeStoreTest.WithoutRoomForTwoImagesTheSaveRunsUnderAJournal`
  - `PublicationBoundary.AMixedGraphImageIsRefusedNotShown`
  - Gap: The format has no partial state to report. A save writes its image beside the live one and moves the image offset, the counters and the digest last; without room for two images it writes in place under a write journal. An interrupted save therefore leaves the previous store, and a store whose records do not match the committed digest (a mix of two saves) or fail verification is withheld as invalid. STO-04 places presence and validity in an upgraded descriptor, not yet specified; until then "partial" cannot be told apart from "invalid".
- **Invalid store**
  - `Corruptions/WithheldStoreTest.ViewIsWithheldAndNoWriterOverwritesTheStore/NonFiniteWeight`
  - `Corruptions/WithheldStoreTest.VerificationIsTracedAsWithheld/UnknownType`
  - `EdgeStoreTest.TheDigestRefusesRecordsThatStillValidate`
  - `EdgeStoreTest.AnImageAwayFromTheStartNeedsItsVersion`
  - `PublicationBoundary.AMixedGraphImageIsRefusedNotShown`
- **Populated store**
  - `StoreStatesTest.PopulatedStoreLoadsVerified`
- **Never silently reconstruct curated state**
  - `Corruptions/WithheldStoreTest.ViewIsWithheldAndNoWriterOverwritesTheStore/EndpointOutOfRange`
  - `Corruptions/WithheldStoreTest.RawIngestMergeRefusesBeforeWriting/InconsistentHeader`
  - `StoreStatesTest.CommittedEmptyLoadsZeroArcsAndNeverDerives`
  - `PublicationBoundary.AMixedGraphImageIsRefusedNotShown`

## T15

Delete entity 0, query its vector at k=1 and k=4, check every adapter, recycle its slot and reject a stale selection

Contracts: ID-04, RET-03.

- **Delete entity 0 and query its vector at k=1 and k=4**
  - `DeletedHitsSessionTest.QueryDeletedVectorAtK1AndK4`
  - `DeletedHitsIndexTest.DestroyedEntityIsNeverEmittedEvenUnretired`
- **Check every adapter**
  - `DeletedHitsSessionTest.CliQueryExcludesTheDeletedRow`
  - `py:test_hnsw.py::test_search_skips_destroyed_entities`
  - `DeletedHitsSessionTest.TheCAbiAttachedIndexExcludesTheDeletedRow`
  - `DeletedHitsSessionTest.TheV2AbiLeavesTheDeletedRowOut`
  - `DeletedHitsSessionTest.EveryCql2RetrievalLeavesTheDeletedRowOut`
  - `py:test_ctypes_layer.py::test_a_deleted_row_stays_out_of_the_ctypes_search`
  - `rust:hnsw_search.rs::a_deleted_row_stays_out_of_the_search`
  - Limit: The agent reaches the arena through CQL text, covered by the CQL 2 statements (NEAREST, SEARCH in every mode, EXPLORE); it has no search path of its own.
- **Recycle its slot**
  - `DeletedHitsSessionTest.RecycledSlotIsNotAnsweredByTheOldNode`
  - `DeletedHitsIndexTest.RetiredNodeIsNeverEmittedAfterRecycle`
- **Reject a stale selection**
  - `CQLDmlTest.StaleProtectedReferenceIsRefusedAndWritesNothing`

## T16

Compare one batch with 6+6. Validate survivors, source spans, generation, policy and explicit canonical rebuild. Fail after each staging boundary

Contracts: ING-04, STO-01.

- **Compare one batch with 6+6**
  - `AppendGate.SixPlusSixMatchesOneBatchOfTwelve`
- **Validate survivors**
  - `AppendGate.SixPlusSixMatchesOneBatchOfTwelve`
  - `AppendGate.TailDeletionsInAnyOrderStillAppendContiguously`
- **Validate source spans**
  - `AppendGate.SixPlusSixRecordsTheSameSpansAndTwoGenerations`
- **Validate generation**
  - `AppendGate.SixPlusSixRecordsTheSameSpansAndTwoGenerations`
  - `Collection.GenerationsShareObjectsAndAssembleToTheirSealedFiles`
  - `Collection.ParentsAndOperationIdsAreChecked`
  - Limit: For the mutable arena the generation is the superblock epoch and the lineage run; for a sealed collection it is the STO-03 generation that CURRENT names, checked against its parent and operation id.
- **Validate policy**
  - `RepresentationProfile.AppendUnderAnotherEncoderIsRefusedBeforeAnyWrite`
  - `AppendGate.IngestIntoAGappedArenaWritesNothing`
  - `AppendGate.InsertMayFillOneHoleButNotTwo`
  - `PublicationBoundary.AForeignOrMissingLedgerNeverCertifiesAResume`
  - `PublicationBoundary.AnUnverifiedLedgerNeverChoosesTheQueryEncoder`
- **Explicit canonical rebuild**
  - `AppendGate.CompactionClosesGapsAndKeepsRowsFieldsAndCuratedRelations`
  - `AppendGate.TheStoredGraphKeepsItsHistoryAndTheCanonicalDerivationDoesNot`
  - Limit: The stored graph keeps its history: an append adds the new rows' k-NN choices to the relations already stored, so one batch and 6 + 6 may commit different pairs. The canonical derivation is a named projection built from the live rows, which is the same for both.
- **Fail after each staging boundary**
  - `WriteJournalTest.ALoadInterruptedAtAnyBoundaryRollsBackAndThenReplaysTheSame`
  - `AppendGate.AnInterruptedCompactionLeavesNoArenaAtTheDestination`
  - `IngestCheckpoints.AFailedCheckpointKeepsTheEarlierOnesAndResumeFinishes`
  - `PublicationBoundary.AnIngestAfterAnInterruptedWriteKeepsItsOwnRowsThroughRecovery`
  - `PublicationBoundary.AResumeAfterAnInterruptedWriteIngestsWhatNeverCommitted`
  - `PublicationBoundary.AReaderNeverSeesAWriteInProgress`
  - `PublicationBoundary.AnInPlaceWriteWaitsForNoReaderAndIsRefused`
  - `WriteJournalTest.AReaderRefusesAWriteInProgressAndAnyPendingJournal`
  - `EdgeStoreTest.AnInterruptedSaveLeavesThePreviousImageWhole`
  - `EdgeStoreTest.WithoutRoomForTwoImagesTheSaveRunsUnderAJournal`
  - `PublicationBoundary.AnInterruptedLinkRestoresRelationsAndAssertionsTogether`

## T17

Existing CQL grammar remains usable. Reject unknown options and unused keys. A zero-work limit emits no changes. Distinguish write and export

Contracts: CQL-03, INT-02.

- **Existing CQL grammar remains usable**
  - `CqlContract.DocumentedStatementsStillParse`
- **Reject unknown options**
  - `CqlContract.UnknownOptionsAreRefusedByName`
  - `TypedReads.UnknownOptionPointsAtItsBytesAndSuggests`
- **Reject unused keys**
  - `CqlContract.AcceptedButIgnoredKeysAreRefused`
  - `ConfigRegistry.TyposAndDeadSectionsAreReportedWithSuggestions`
- **A zero-work limit emits no changes**
  - `CqlContract.ZeroWorkLimitsEmitNoChanges`
  - `py:test_cql.py::test_predict_reports_exact_topk_and_refuses_unknown_options`
- **Distinguish write and export**
  - `CqlContract.WriteAndExportAreDistinctEffects`

## T18

Exercise owner queue, UI, IPC capture, callback and cancellation concurrently. Verify one command outcome per request and matching frame watermark

Contracts: ARC-04, API-03.

- **Exercise owner queue, UI, IPC capture, callback and cancellation concurrently**
  - `OwnerLaneIpcTest.CancellationsJoinTheRaceAndEveryRequestHasOneOutcome`
  - `OwnerLaneIpcTest.UiCommandsAndCapturesRaceToOneConsistentTimeline`
  - `Cancel.IpcCancelDropsAQueuedCommandAndStopsTheRunningOne`
  - `OwnerLaneIpcTest.RequestQueuedAtShutdownIsAnsweredOnceAndNeverRun`
- **One command outcome per request**
  - `OwnerLaneIpcTest.CancellationsJoinTheRaceAndEveryRequestHasOneOutcome`
  - `OwnerLaneIpcTest.UiCommandsAndCapturesRaceToOneConsistentTimeline`
  - `OwnerLaneIpcTest.RequestQueuedAtShutdownIsAnsweredOnceAndNeverRun`
  - `OwnerLaneIpcTest.UnreadRequestsAreCancelledWhenTheServerStops`
- **Matching frame watermark**
  - `OwnerLaneIpcTest.UiCommandsAndCapturesRaceToOneConsistentTimeline`

## T19

Old file, bounded history, repeated and missing events, restart and slow subscriber. No double insertion or unlabeled reconstruction

Contracts: UX-03, UX-04, EXP-03.

- **Old file**
  - `LiveViewFiles.OldFileSaysItsHistoryIsUnknown`
- **Bounded history**
  - `LiveViewFiles.BoundedHistoryNamesItsLeftBoundaryInBothFormats`
- **Repeated events**
  - `LiveViewClient.RepeatsDropHolesAskForAFrameAndNothingIsAppendedTwice`
  - `LiveSequencer.OverlappingBatchSkipsOnlyTheRepeatedPrefix`
  - `LiveViewClient.ConflictingRepeatResynchronizes`
- **Missing events**
  - `LiveViewClient.RepeatsDropHolesAskForAFrameAndNothingIsAppendedTwice`
  - `LiveSequencer.WorkedStreamFromTheSpec`
- **Restart**
  - `LiveSequencer.RestartIsANewStream`
  - `LiveViewServer.RestartedEngineIsANewStream`
- **Slow subscriber**
  - `LiveViewServer.SlowSubscriberIsResynchronizedWithoutBlockingTheRecorder`
- **No double insertion**
  - `LiveViewClient.RepeatsDropHolesAskForAFrameAndNothingIsAppendedTwice`
  - `OwnerLaneIpcTest.UiCommandsAndCapturesRaceToOneConsistentTimeline`
- **No unlabeled reconstruction**
  - `LiveSequencer.LegacyAndOfflineAreLabeledHonestly`
  - `LiveViewFiles.OldFileSaysItsHistoryIsUnknown`

## T20

Constant triangle, zero-weight coordinates, invalid projection and three distinct categories. Report residual, dimension and parity separately

Contracts: STR-03.

- **Constant triangle**
  - `SheafTriangle.ConstantTriangleGivesThreeDifferentAnswers`
- **Zero-weight coordinates**
  - `SheafTriangle.ZeroWeightRowsAreAbsentAndRepeatsAreSeparateRows`
  - `SheafRestriction.ZeroWeightDropsCoordinate`
- **Invalid projection**
  - `SheafRestriction.InvalidSpecIsRefusedUnderStrict`
  - `SheafRestriction.InvalidSpecFallsBackToIdentity`
- **Three distinct categories**
  - `SheafTriangle.CategoriesChangeResidualAndParityButNotDimension`
- **Report residual, dimension and parity separately**
  - `SheafTriangle.ConstantTriangleGivesThreeDifferentAnswers`
  - `SheafTriangle.CategoriesChangeResidualAndParityButNotDimension`

## T21

Compare graph source and live result identities across CLI, nanobind, ctypes, agent, C and Rust. Test absent callbacks and a closed owner

Contracts: API-03, INT-02.

- **Compare graph source and live result identities across CLI, nanobind, ctypes, agent, C and Rust**
  - `py:test_session_parity.py::test_every_client_resolves_the_same_session`
  - `SessionResolverTest.CSessionMatchesTheCppSession`
  - `rust:session_identity.rs::session_reports_identity_and_stamps_results`
  - `rust:cql2_parity.rs::rust_and_the_cli_produce_the_same_records`
  - `rust:session_identity.rs::rust_and_the_cli_resolve_the_same_graph_source_field_by_field`
- **Test absent callbacks**
  - `py:test_session_parity.py::test_absent_callbacks_are_visible_before_use`
  - `ContextCapabilities.NameExactlyWhatIsWired`
- **Test a closed owner**
  - `py:test_session_parity.py::test_a_closed_owner_refuses_work_and_pins_survive`
  - `py:test_cql2.py::test_a_shared_session_may_close_first`

## T22

Minimal and optional builds, available SIMD paths, JSON output and effective configuration. Separate socket-denied and socket-enabled hosts

Contracts: OPS-02, UX-01.

- **Minimal and optional builds**
  - `BuildInfo.DescribesThisBuild`
  - `ctest:build_profile`
  - Limit: Each configured tree checks its own profile (ctest build_profile): the default, minimal (TUI and plugins off) and visualizer builds are checked where those trees are built; other operating systems are not built here
- **Available SIMD paths**
  - `SimdVec.BackendSupportFollowsTheCpuNotTheSelection`
  - `SimdVec.ForcedBackend_ScalarVsAvx2_Equivalence`
  - `SimdVec.ForcedBackend_ScalarVsAvx512_Equivalence`
  - `SimdVec.TheScalarKernelsFollowTheCanonicalOrder`
  - `Golden.EveryBackendThisHostRunsGivesTheExpectedRecords`
  - `BuildInfo.DescribesThisBuild`
  - Limit: The x86-64 clones are compared with the scalar baseline bit for bit only on a host that can run them: this host runs AVX2, not AVX-512. The scalar kernels are pinned to the canonical order on every host, and the golden run is replayed under each backend the host runs.
- **JSON output**
  - `Doctor.ReportsBuildIpcAndConfigurationSources`
  - `Cql2Cli.TheFieldNotesScriptRunsAsJsonLines`
  - `Doctor.ReadsAnArenaWithoutWritingIt`
- **Effective configuration**
  - `Doctor.ReportsBuildIpcAndConfigurationSources`
- **Separate socket-denied and socket-enabled hosts**
  - `BuildInfo.SocketProbeTellsPermittedFromDenied`
  - `Doctor.ReportsBuildIpcAndConfigurationSources`
